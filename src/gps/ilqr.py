"""
The implementation of iLQR for the baseline GPS 
"""

import numpy as np 
import mujoco 
from dataclasses import dataclass 

from src.envs.base import BaseEnv

@dataclass 
class iLQRConfig:
    H: int = 64          
    max_iters: int = 2   # Kept low since we replan every single step anyway
    tol: float = 1e-4    
    fd_eps: float = 1e-5 
    mu_min: float = 1e-6 
    mu_max: float = 1e10 
    mu_init: float = 1.0 
    delta_0: float = 2.0 
    alphas: tuple[float, ...] = (1.0, 0.5) 

class iLQR:
    def __init__(self, env: BaseEnv, cfg: iLQRConfig):
        self.env = env 
        self.cfg = cfg
        self.H = cfg.H
        
        self.nu = env.action_dim
        # mjd_transitionFD uses 2*nv for state derivatives (dqpos, dqvel)
        self.nx = 2 * env.model.nv 
        
        self.act_low, self.act_high = env.action_bounds
        self.reset()

    def reset(self):
        self.U = np.zeros((self.H, self.nu))

    def _get_x(self):
        """Extracts [qpos, qvel] for the matrix math state."""
        return np.concatenate([self.env.data.qpos, self.env.data.qvel])

    def _linearize_dynamics(self, state: np.ndarray, action: np.ndarray):
        self.env.set_state(state)
        self.env.data.ctrl[:] = action
        mujoco.mj_forward(self.env.model, self.env.data)
        
        A = np.zeros((self.nx, self.nx))
        B = np.zeros((self.nx, self.nu))
        
        mujoco.mjd_transitionFD(
            self.env.model, self.env.data, 
            self.cfg.fd_eps, 1, A, B, None, None
        )
        return A, B

    def _get_cost_derivatives(self, state: np.ndarray, action: np.ndarray):
        """Finite-differences the environment's actual running_cost, including sensors."""
        eps = self.cfg.fd_eps
        nx, nu = self.nx, self.nu
        
        l_x = np.zeros(nx)
        l_u = np.zeros(nu)
        
        # Helper to format state/action/sensors for your vectorized running_cost
        def calc_cost(s, u):
            s_batch = s.reshape(1, 1, -1)
            u_batch = u.reshape(1, 1, -1)
            # Grab the current sensor readings (updated via mj_forward)
            sens_batch = self.env.data.sensordata.copy().reshape(1, 1, -1)
            return self.env.running_cost(s_batch, u_batch, sens_batch)[0, 0]

        # --- 1. Get Base Cost ---
        self.env.set_state(state)
        self.env.data.ctrl[:] = action
        mujoco.mj_forward(self.env.model, self.env.data) # Refresh sensors
        base_cost = calc_cost(state, action)
        base_x = self._get_x() 
        
        # --- 2. State Gradient (l_x) ---
        for i in range(nx):
            x_eps = base_x.copy()
            x_eps[i] += eps
            
            self.env.set_state(state)
            nq = self.env.model.nq
            self.env.data.qpos[:] = x_eps[:nq]
            self.env.data.qvel[:] = x_eps[nq:]
            
            # Step physics forward instantly to update the tip sensor position
            mujoco.mj_forward(self.env.model, self.env.data)
            
            state_eps = self.env.get_state()
            l_x[i] = (calc_cost(state_eps, action) - base_cost) / eps
            
        # --- 3. Action Gradient (l_u) ---
        # Reset state to base so sensors are correct for action perturbations
        self.env.set_state(state)
        mujoco.mj_forward(self.env.model, self.env.data) 
        
        for i in range(nu):
            u_eps = action.copy()
            u_eps[i] += eps
            l_u[i] = (calc_cost(state, u_eps) - base_cost) / eps
            
        # Approximate Hessians for stability
        l_xx = np.eye(nx) * 1.0
        l_uu = np.eye(nu) * 0.1
        l_xu = np.zeros((nx, nu))
        
        return l_x, l_u, l_xx, l_uu, l_xu

    
    def optimize_trajectory(self, initial_state: np.ndarray, nominal_actions: np.ndarray, horizon: int):
        """
        Runs full iLQR over an entire trajectory for Guided Policy Search.
        Returns: optimized observations, optimized actions, final trajectory cost.
        """
        mu = self.cfg.mu_init

        # GPS requires a deeper line search to converge smoothly
        alphas = (1.0, 0.5, 0.25, 0.125, 0.0625)

        # Initialize Nominal Trajectory
        x_seq = np.zeros((horizon + 1, self.nx))
        u_seq = nominal_actions.copy()
        state_seq = []

        # Forward Rollout
        self.env.set_state(initial_state)
        x_seq[0] = self._get_x()
        state_seq.append(initial_state.copy())

        current_cost = 0.0
        for t in range(horizon):
            _, cost, _, _ = self.env.step(u_seq[t])
            current_cost += cost
            x_seq[t+1] = self._get_x()
            state_seq.append(self.env.get_state())

        for iteration in range(self.cfg.max_iters):
            # --- BACKWARD PASS ---
            V_x = np.zeros(self.nx)
            V_xx = np.zeros((self.nx, self.nx))

            k_seq = np.zeros((horizon, self.nu))
            K_seq = np.zeros((horizon, self.nu, self.nx))

            backward_pass_failed = False

            for t in reversed(range(horizon)):
                full_state_t = state_seq[t]
                u_t = u_seq[t]

                A, B = self._linearize_dynamics(full_state_t, u_t)
                l_x, l_u, l_xx, l_uu, l_xu = self._get_cost_derivatives(full_state_t, u_t)

                Q_x = l_x + A.T @ V_x
                Q_u = l_u + B.T @ V_x
                Q_xx = l_xx + A.T @ V_xx @ A
                Q_uu = l_uu + B.T @ V_xx @ B
                Q_xu = l_xu + A.T @ V_xx @ B

                Q_uu_reg = Q_uu + mu * np.eye(self.nu)

                try:
                    Q_uu_inv = np.linalg.inv(Q_uu_reg)
                    k = -Q_uu_inv @ Q_u
                    K = -Q_uu_inv @ Q_xu.T
                except np.linalg.LinAlgError:
                    backward_pass_failed = True
                    break

                V_x = Q_x + K.T @ Q_uu @ k + K.T @ Q_u + Q_xu @ k
                V_xx = Q_xx + K.T @ Q_uu @ K + K.T @ Q_xu.T + Q_xu @ K

                k_seq[t] = k
                K_seq[t] = K

            if backward_pass_failed:
                mu = min(mu * self.cfg.delta_0, self.cfg.mu_max)
                continue

            # --- FORWARD PASS (Line Search) ---
            accept_step = False
            for alpha in alphas:
                self.env.set_state(initial_state)
                x_new = self._get_x()
                u_new_seq = np.zeros_like(u_seq)
                state_new_seq = [initial_state.copy()]

                new_cost = 0.0
                for t in range(horizon):
                    # Control update rule: u = u_nom + alpha*k + K*(x - x_nom)
                    u_new = u_seq[t] + alpha * k_seq[t] + K_seq[t] @ (x_new - x_seq[t])
                    u_new = np.clip(u_new, self.act_low, self.act_high)
                    u_new_seq[t] = u_new

                    _, step_cost, _, _ = self.env.step(u_new)
                    new_cost += step_cost
                    x_new = self._get_x()
                    state_new_seq.append(self.env.get_state())

                if new_cost < current_cost:
                    # Trajectory improved! Keep it.
                    u_seq = u_new_seq
                    # Dummy sizing for x_seq just to bypass bounds checking on the next backward pass
                    x_seq = np.vstack([self._get_x() for _ in range(horizon + 1)])
                    state_seq = state_new_seq

                    # Cost dropped, so we decrease regularisation
                    mu = max(mu / self.cfg.delta_0, self.cfg.mu_min)

                    # Check for convergence
                    if (current_cost - new_cost) < self.cfg.tol:
                        accept_step = "converged"

                    current_cost = new_cost
                    if accept_step != "converged":
                        accept_step = True
                    break

            if accept_step == "converged":
                break
            elif not accept_step:
                # Step rejected, increase regularisation
                mu = min(mu * self.cfg.delta_0, self.cfg.mu_max)
                if mu >= self.cfg.mu_max:
                    break

        # Re-rollout one last time to capture the final `obs` arrays for the neural network
        opt_obs = []
        self.env.set_state(initial_state)
        for t in range(horizon):
            opt_obs.append(self.env._get_obs())
            self.env.step(u_seq[t])

        return np.array(opt_obs), u_seq, current_cost

    def plan_step(self, state: np.ndarray) -> tuple[np.ndarray, dict]:
        mu = self.cfg.mu_init
        
        # IMPORTANT: Save real world state so our planning doesn't break the simulation!
        real_state = self.env.get_state()
        
        for iteration in range(self.cfg.max_iters):
            # --- 1. FORWARD PASS ---
            x_seq = np.zeros((self.H + 1, self.nx))
            state_seq = [] 
            
            self.env.set_state(state)
            x_seq[0] = self._get_x()
            state_seq.append(state.copy())
            
            for t in range(self.H):
                self.env.step(self.U[t])
                x_seq[t+1] = self._get_x()
                state_seq.append(self.env.get_state())
                
            # --- 2. BACKWARD PASS ---
            V_x = np.zeros(self.nx)
            V_xx = np.zeros((self.nx, self.nx))
            
            k_seq = np.zeros((self.H, self.nu))
            K_seq = np.zeros((self.H, self.nu, self.nx))
            
            for t in reversed(range(self.H)):
                full_state_t = state_seq[t]
                x_t = x_seq[t]
                u_t = self.U[t]
                
                A, B = self._linearize_dynamics(full_state_t, u_t)
                l_x, l_u, l_xx, l_uu, l_xu = self._get_cost_derivatives(full_state_t, u_t)
                
                Q_x = l_x + A.T @ V_x
                Q_u = l_u + B.T @ V_x
                Q_xx = l_xx + A.T @ V_xx @ A
                Q_uu = l_uu + B.T @ V_xx @ B
                Q_xu = l_xu + A.T @ V_xx @ B
                
                Q_uu_reg = Q_uu + mu * np.eye(self.nu)
                
                try:
                    Q_uu_inv = np.linalg.inv(Q_uu_reg)
                    k = -Q_uu_inv @ Q_u
                    K = -Q_uu_inv @ Q_xu.T
                except np.linalg.LinAlgError:
                    mu *= self.cfg.delta_0
                    break 
                
                V_x = Q_x + K.T @ Q_uu @ k + K.T @ Q_u + Q_xu @ k
                V_xx = Q_xx + K.T @ Q_uu @ K + K.T @ Q_xu.T + Q_xu @ K
                
                k_seq[t] = k
                K_seq[t] = K
                
            # --- 3. LINE SEARCH & UPDATE ---
            self.env.set_state(state)
            x_new = self._get_x()
            U_new = np.zeros_like(self.U)
            
            for t in range(self.H):
                u_new = self.U[t] + self.cfg.alphas[0] * k_seq[t] + K_seq[t] @ (x_new - x_seq[t])
                u_new = np.clip(u_new, self.act_low, self.act_high)
                U_new[t] = u_new
                
                self.env.step(u_new)
                x_new = self._get_x()
            
            self.U = U_new
            break # Just 1 iteration for receding horizon performance
            
        # Restore real world!
        self.env.set_state(real_state)
        
        action = np.clip(self.U[0], self.act_low, self.act_high)
        
        # Shift horizon
        self.U[:-1] = self.U[1:]
        self.U[-1] = self.U[-2].copy()
        
        return action, {"cost_min": 0.0}
