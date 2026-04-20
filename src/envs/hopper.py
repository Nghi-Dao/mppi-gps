"""Hopper env — contact-rich locomotion task.

This is the "contact-rich" evaluation environment from the project proposal.
The hopper has intermittent ground contact, making it significantly harder
than the acrobot swing-up task.

Model details (from hopper.xml):
  - 6 generalised positions (qpos): rootx, rootz, rooty, thigh, leg, foot
  - 6 generalised velocities (qvel): corresponding joint velocities
  - 3 actuators: thigh_joint, leg_joint, foot_joint (range [-1, 1])
  - Observation: qpos[1:] (skip root x) + clip(qvel, -10, 10) → 11 dims

The cost function negates the standard Gymnasium Hopper-v5 reward:
  cost = -(forward_velocity_reward + healthy_reward) + ctrl_cost
"""

import mujoco
from mujoco import mjx
import jax
import jax.numpy as jnp
import numpy as np
from pathlib import Path
from jaxtyping import Array, Float
from numpy import ndarray

from src.envs.mujoco_env import MuJoCoEnv

_XML = str(Path(__file__).resolve().parents[2] / "assets" / "hopper.xml")

# Healthy bounds
_Z_MIN = 0.7
_ANGLE_MAX = 0.2


class Hopper(MuJoCoEnv):
    def __init__(
        self,
        frame_skip: int = 4,
        ctrl_cost_weight: float = 0.001,
        forward_reward_weight: float = 1.0,
        healthy_reward: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(model_path=_XML, frame_skip=frame_skip, **kwargs)
        self._nq = self.model.nq  # 6: rootx, rootz, rooty, thigh, leg, foot
        self._nv = self.model.nv  # 6
        self._ctrl_w = ctrl_cost_weight
        self._fwd_w = forward_reward_weight
        self._healthy_reward = healthy_reward

    def get_mjx_rollout_fn(self):
        """Builds a JIT-compiled GPU rollout function for MPPI."""
        mjx_model = mjx.put_model(self.model)

        def jax_running_cost(qpos, qvel, action):
            vx = qvel[0]
            ctrl_cost = jnp.sum(jnp.square(action))
            z = qpos[1]
            angle = qpos[2]
            
            z_ok = z > _Z_MIN
            angle_ok = jnp.abs(angle) < _ANGLE_MAX
            healthy = jnp.logical_and(z_ok, angle_ok).astype(jnp.float32)
            
            return (-self._fwd_w * vx) - (self._healthy_reward * healthy) + (self._ctrl_w * ctrl_cost)

        def step_fn(data, action):
            data = data.replace(ctrl=action)
            
            def skip_step(i, d):
                return mjx.step(mjx_model, d)
            
            data = jax.lax.fori_loop(0, self._frame_skip, skip_step, data)
            cost = jax_running_cost(data.qpos, data.qvel, action)
            
            # Reconstruct standard state vector [time, qpos, qvel] for compatibility
            state_vec = jnp.concatenate([jnp.array([data.time]), data.qpos, data.qvel])
            
            return data, (cost, state_vec)

        def rollout_fn(data, actions):
            _, (costs, states) = jax.lax.scan(step_fn, data, actions)
            return costs, states

        batched_rollout = jax.vmap(rollout_fn, in_axes=(0, 0))
        return jax.jit(batched_rollout)

    def reset(
        self,
        state: Float[ndarray, "state_dim"] | None = None,
    ) -> np.ndarray:
        if state is not None:
            return super().reset(state=state)

        obs = super().reset()
        self.data.qpos[:] += np.random.uniform(-0.005, 0.005, size=self._nq)
        self.data.qvel[:] += np.random.uniform(-0.005, 0.005, size=self._nv)
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs()

    def _is_healthy(self, qpos_z: np.ndarray, qpos_angle: np.ndarray,
                    obs: np.ndarray | None = None) -> np.ndarray:
        z_ok = qpos_z > _Z_MIN
        angle_ok = np.abs(qpos_angle) < _ANGLE_MAX
        healthy = z_ok & angle_ok
        if obs is not None:
            state_ok = np.all(np.isfinite(obs)) & np.all(np.abs(obs) < 100.0)
            healthy = healthy & state_ok
        return healthy

    def running_cost(
        self,
        states: Float[Array, "K H nstate"],
        actions: Float[Array, "K H nu"],
        sensordata: Float[Array, "K H nsensor"] | None = None,
    ) -> Float[Array, "K H"]:
        qpos = self.state_qpos(states) 
        qvel = self.state_qvel(states) 
        vx = qvel[:, :, 0]
        ctrl_cost = np.sum(np.square(actions), axis=-1)
        z = qpos[:, :, 1]       
        angle = qpos[:, :, 2]   
        healthy = self._is_healthy(z, angle).astype(np.float64)

        cost = (
            -self._fwd_w * vx
            - self._healthy_reward * healthy
            + self._ctrl_w * ctrl_cost
        )
        return cost

    def terminal_cost(
        self,
        states: Float[Array, "K nstate"],
        sensordata: Float[Array, "K nsensor"] | None = None,
    ) -> Float[Array, "K"]:
        return np.zeros(states.shape[0])

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        obs, cost, _, info = super().step(action)
        z = self.data.qpos[1]
        angle = self.data.qpos[2]
        done = not self._is_healthy(
            np.array(z), np.array(angle), obs
        ).item()
        return obs, cost, done, info

    def _get_obs(self) -> np.ndarray:
        return np.concatenate([
            self.data.qpos[1:],
            np.clip(self.data.qvel, -10.0, 10.0),
        ])

    def state_to_obs(self, states: np.ndarray) -> np.ndarray:
        qpos = self.state_qpos(states)[..., 1:]  
        qvel = np.clip(self.state_qvel(states), -10.0, 10.0)
        return np.concatenate([qpos, qvel], axis=-1)

    @property
    def obs_dim(self) -> int:
        return (self._nq - 1) + self._nv
