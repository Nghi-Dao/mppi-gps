"""Humanoid env — contact-rich locomotion task.

Supports two running-cost modes:
  - ``v1``: Gymnasium-style additive forward reward + alive bonus
    with quadratic control penalty.
  - ``v2``: a dm_control-style multiplicative walk/run reward. The humanoid only gets
    rewarded for moving forward when it is standing upright.
"""

import mujoco
import numpy as np
from pathlib import Path
from jaxtyping import Array, Float
from numpy import ndarray

from src.envs.mujoco_env import MuJoCoEnv

# Make sure you have a standard humanoid.xml in your assets folder!
_XML = str(Path(__file__).resolve().parents[2] / "assets" / "humanoid.xml")

# Healthy bounds — the humanoid is considered "fallen" (done=True) if
# z position drops below _Z_MIN or exceeds _Z_MAX.
# These values match Gymnasium's Humanoid-v5 defaults.
_Z_MIN = 1.0
_Z_MAX = 2.0
_VALID_COST_MODES = {"v1", "v2"}


class Humanoid(MuJoCoEnv):
    def __init__(
        self,
        frame_skip: int = 5,
        ctrl_cost_weight: float = 0.1,
        forward_reward_weight: float = 1.25,
        healthy_reward: float = 5.0,
        cost_mode: str = "v1",
        **kwargs,
    ) -> None:
        super().__init__(model_path=_XML, frame_skip=frame_skip, **kwargs)
        self._nq = self.model.nq  # typically 24 for standard humanoid
        self._nv = self.model.nv  # typically 23 for standard humanoid
        self._ctrl_w = ctrl_cost_weight
        self._fwd_w = forward_reward_weight
        self._healthy_reward = healthy_reward
        
        if cost_mode not in _VALID_COST_MODES:
            raise ValueError(
                f"Unknown humanoid cost_mode={cost_mode!r}. "
                f"Expected one of {sorted(_VALID_COST_MODES)}."
            )
        self._cost_mode = cost_mode

        # Sensor layout from assets/humanoid.xml (Assuming similar layout style to Hopper):
        #   head_pos            framepos(body=head)         -> 3 floats
        #   pelvis_subtreelinvel subtreelinvel(body=pelvis) -> 3 floats
        self._head_pos_slice = slice(0, 3)
        self._torso_linvel_slice = slice(3, 6)
        self._public_sensor_dim = 0

    def reset(
        self,
        state: Float[ndarray, "state_dim"] | None = None,
    ) -> np.ndarray:
        if state is not None:
            # Deterministic reset to a captured state
            return super().reset(state=state)

        obs = super().reset()
        # Small random perturbation around the default pose
        self.data.qpos[:] += np.random.uniform(-0.01, 0.01, size=self._nq)
        self.data.qvel[:] += np.random.uniform(-0.01, 0.01, size=self._nv)
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs()

    def _is_healthy(self, qpos_z: np.ndarray, obs: np.ndarray | None = None) -> np.ndarray:
        """Vectorised health check. Works for both scalar and batched inputs."""
        z_ok = (qpos_z > _Z_MIN) & (qpos_z < _Z_MAX)
        healthy = z_ok
        if obs is not None:
            # Humanoid easily generates huge observation spikes if it folds onto itself
            state_ok = np.all(np.isfinite(obs)) & np.all(np.abs(obs) < 100.0)
            healthy = healthy & state_ok
        return healthy

    def _tolerance(
        self,
        x: np.ndarray,
        bounds: tuple[float, float],
        margin: float = 0.0,
        sigmoid: str = "gaussian",
        value_at_margin: float = 0.1,
    ) -> np.ndarray:
        """Minimal copy of dm_control's tolerance helper for reward terms."""
        lower, upper = bounds
        in_bounds = (lower <= x) & (x <= upper)
        if margin == 0.0:
            return np.where(in_bounds, 1.0, 0.0)

        d = np.where(x < lower, lower - x, x - upper) / margin
        if sigmoid == "linear":
            scaled = d * (1.0 - value_at_margin)
            return np.where(np.abs(scaled) < 1.0, 1.0 - scaled, 0.0)
        raise ValueError(f"Unsupported sigmoid={sigmoid!r} for Humanoid tolerance.")
    
    def _running_cost_v1(
        self,
        states: Float[Array, "K H nstate"],
        actions: Float[Array, "K H nu"],
    ) -> Float[Array, "K H"]:
        qpos = self.state_qpos(states)
        qvel = self.state_qvel(states)

        vx = qvel[:, :, 0]
        ctrl_cost = np.sum(np.square(actions), axis=-1)

        z = qpos[:, :, 2]
        healthy = self._is_healthy(z).astype(np.float64)

        # ---- heading (face forward) cost ----
        w = qpos[:, :, 3]
        x = qpos[:, :, 4]
        y = qpos[:, :, 5]
        zq = qpos[:, :, 6]

        fx = 1.0 - 2.0 * (y*y + zq*zq)
        forward_align = fx
        heading_cost = (1.0 - forward_align)

        # ---- NEW: posture (stand upright) cost ----
        # Extract the Z-component of the local 'up' vector rotated into the world frame
        # Formula for the Z-component of the rotated +Z axis:
        uz = 1.0 - 2.0 * (x*x + y*y)

        # Penalize leaning (0 when perfectly upright, larger when slouching)
        posture_cost = (1.0 - uz)

        return (
            -self._fwd_w * vx
            - self._healthy_reward * healthy
            + self._ctrl_w * ctrl_cost
            + heading_cost
            #+ (1 * posture_cost)  # Adjust this weight (e.g., 3.0) until the slouching stops
        )


    def _running_cost_v2(
        self,
        sensordata: Float[Array, "K H nsensor"],
    ) -> Float[Array, "K H"]:
        head_z = sensordata[:, :, self._head_pos_slice.stop - 1]
        torso_vx = sensordata[:, :, self._torso_linvel_slice.start]

        standing = self._tolerance(
            head_z,
            bounds=(1.4, 2.0),
            margin=0.4,
            sigmoid="linear"
        )
        moving = self._tolerance(
            self._fwd_w * torso_vx,
            bounds=(2.0, float("inf")),
            margin=2.0,
            value_at_margin=0.5,
            sigmoid="linear",
        )
        reward = standing * moving
        return -reward

    def _public_sensordata(self, sensordata: np.ndarray) -> np.ndarray:
        return sensordata[..., :self._public_sensor_dim]

    def running_cost(
        self,
        states: Float[Array, "K H nstate"],
        actions: Float[Array, "K H nu"],
        sensordata: Float[Array, "K H nsensor"] | None = None,
    ) -> Float[Array, "K H"]:
        if self._cost_mode == "v1":
            return self._running_cost_v1(states, actions)
        return self._running_cost_v2(sensordata)

    def terminal_cost(
        self,
        states: Float[Array, "K nstate"],
        sensordata: Float[Array, "K nsensor"] | None = None,
    ) -> Float[Array, "K"]:
        return np.zeros(states.shape[0])

    def batch_rollout(
        self,
        initial_state: np.ndarray,
        action_sequences: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        actions_expanded = np.repeat(action_sequences, self._frame_skip, axis=1)
        states_full, sensordata_full = self._rollout_ctx.rollout(
            self.model,
            self._data_pool,
            initial_state,
            actions_expanded,
        )

        states = states_full[:, ::self._frame_skip, :]
        private_sensordata = sensordata_full[:, ::self._frame_skip, :]
        costs = (
            self.running_cost(states, action_sequences, private_sensordata).sum(axis=1)
            + self.terminal_cost(states[:, -1, :], private_sensordata[:, -1, :])
        )
        public_sensordata = self._public_sensordata(private_sensordata)
        return states, costs, public_sensordata

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        obs, cost, _, info = super().step(action)
        z = self.data.qpos[2]
        done = not self._is_healthy(np.array(z), obs).item()
        return obs, cost, done, info

    def _get_obs(self) -> np.ndarray:
        """Policy observation: qpos[2:] (skip root x and y) + clipped qvel."""
        return np.concatenate([
            self.data.qpos[2:],
            np.clip(self.data.qvel, -10.0, 10.0),
        ])

    def state_to_obs(self, states: np.ndarray) -> np.ndarray:
        """Convert batched full physics states to policy observations."""
        qpos = self.state_qpos(states)[..., 2:]  # skip root x, y
        qvel = np.clip(self.state_qvel(states), -10.0, 10.0)
        return np.concatenate([qpos, qvel], axis=-1)

    @property
    def obs_dim(self) -> int:
        # qpos (skip root x, y) + full qvel
        return (self._nq - 2) + self._nv
