"""information theoretic mppi (2018 Williams et al.)"""
import numpy as np
import jax
import jax.numpy as jnp
from mujoco import mjx

from src.envs.base import BaseEnv
from src.utils.config import MPPIConfig
from src.utils.math import (
    compute_weights, effective_sample_size
)

class MPPI:

    def __init__(self, env: BaseEnv, cfg: MPPIConfig):
        self.env = env
        self.cfg = cfg
        self.K = cfg.K
        self.H = cfg.H
        self.lam = cfg.lam
        self.sigma = cfg.noise_sigma

        self.nu = env.action_dim
        self.act_low, self.act_high = env.action_bounds

        # Initialize the JAX GPU rollout function
        self.mjx_rollout = self.env.get_mjx_rollout_fn()

        self.reset()

        self._last_states = None
        self._last_actions = None
        self._last_weights = None
        self._last_costs = None
        self._last_sensordata = None

    def reset(self):
        self.U = np.zeros((self.H, self.nu))

    def plan_step(
            self,
            state: np.ndarray,
            prior = None,
    ) -> tuple[np.ndarray, dict]:
        """running one MPPI iteration"""
        eps = np.random.randn(self.K, self.H, self.nu) * self.sigma
        U_perturbed = self.U[None, :, :] + eps

        # clamp before rollout
        U_clipped = np.clip(U_perturbed, self.act_low, self.act_high)

        # ---------------------------------------------------------
        # GPU Parallel Rollout (MJX)
        # ---------------------------------------------------------
        # Sync the current CPU environment data to MJX
        mjx_data = mjx.put_data(self.env.model, self.env.data)
        
        # Replicate the data K times to form a batch
        batched_data = jax.tree_util.tree_map(
            lambda x: jnp.repeat(x[None, ...], self.K, axis=0), 
            mjx_data
        )
        
        # Execute rollout on GPU
        costs_jax, states_jax = self.mjx_rollout(batched_data, jnp.array(U_clipped))

        # Pull back to CPU for numpy logic
        step_costs = np.array(costs_jax)      # Shape: (K, H)
        costs = step_costs.sum(axis=1)        # Shape: (K,) - Total cost per trajectory
        states = np.array(states_jax)


        sensordata = None
        # ---------------------------------------------------------

        # baseline warm start
        baseline_log_ratio = -np.sum(self.U[None, :, :] * eps, axis=(1, 2)) / (self.sigma ** 2)

        log_prior = baseline_log_ratio
        log_proposal = None

        if prior is not None:
            log_prior = log_prior + prior(states, U_clipped)

        # compute weights
        lam = self.lam
        # Assuming compute_weights expects trajectories sum; if it expects KxH, remove np.sum
        weights = compute_weights(costs, lam, log_prior, log_proposal)
        self._last_weights = weights
        n_eff = effective_sample_size(weights)

        if self.cfg.adaptive_lam:
            for _ in range(5):
                if n_eff < self.cfg.n_eff_threshold:
                    lam *= 2.0
                elif n_eff > 0.75 * self.K:
                    lam *= 0.5
                else:
                    break
                lam = np.clip(lam, 0.01, 100.0)
                weights = compute_weights(costs, lam, log_prior, log_proposal)
                n_eff = effective_sample_size(weights)
            self.lam = lam

        # compute the weighted mean
        self.U = self.U + np.einsum('k, kha -> ha', weights, eps)
        self.U = np.clip(self.U, self.act_low, self.act_high)

        # extract action
        action = self.U[0].copy()

        # shift horizon
        self.U[:-1] = self.U[1:]
        self.U[-1] = self.U[-2].copy()

        # store for GPS
        self._last_states = states
        self._last_actions = U_clipped
        self._last_weights = weights
        self._last_costs = costs
        self._last_sensordata = sensordata

        info = {
            'cost_mean': np.mean(costs),
            'cost_min': np.min(costs),
            'lam': lam,
        }
        return action, info

    def get_rollout_data(self) -> dict:
        return {
            'states': self._last_states,
            'actions': self._last_actions,
            'weights': self._last_weights,
            'costs': self._last_costs,
            'sensordata': self._last_sensordata,
            }
