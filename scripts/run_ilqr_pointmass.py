import mujoco
import numpy as np

from src.envs.point_mass import PointMass
from src.gps.ilqr import iLQR, iLQRConfig
import imageio

def main():
    env = PointMass()
    
    # Notice we match the Horizon (H) to your MPPI baseline
    cfg = iLQRConfig(H=64, max_iters=5)
    controller = iLQR(env, cfg)

    renderer = mujoco.Renderer(env.model, height=480, width=640)
    frames = []

    for vid in range(2):
        env.reset()
        controller.reset()
        state = env.get_state()
        
        for t in range(500):
            # API is exactly the same as MPPI!
            action, info = controller.plan_step(state)
            
            _, cost, _, _ = env.step(action)
            state = env.get_state()

            renderer.update_scene(env.data)
            frames.append(renderer.render().copy())

            if t % 20 == 0:
                pos = env.data.qpos.copy()
                vel = env.data.qvel.copy()
                print(
                    f"iLQR step={t:4d} cost={cost:.3f} "
                    f"pos=({pos[0]:.3f}, {pos[1]:.3f}) "
                    f"vel=({vel[0]:.3f}, {vel[1]:.3f})"
                )
        
    video_path = "ilqr_pointmass.mp4"
    print(f"Saving video to {video_path}...")
    imageio.mimsave(video_path, frames, fps=30)
    print("Done! You can now watch the iLQR agent.")


if __name__ == "__main__":
    main()
