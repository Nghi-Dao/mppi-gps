"""Script to run iLQR on the Acrobot environment."""

import mujoco
import numpy as np

from src.envs.acrobot import Acrobot
from src.gps.ilqr import iLQR, iLQRConfig
import imageio


def main():
    # 1. Initialize environment and configuration
    env = Acrobot()
    env.model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    cfg = iLQRConfig(
        max_iters=50,
        tol=1e-6,
        fd_eps=1e-6,
        mu_init=1.0
    )
    
    # 2. Instantiate the controller
    # (Assuming you will implement __init__(self, env, cfg) in src/gps/ilqr.py)
    controller = iLQR(env, cfg)

    # 3. Setup rendering
    renderer = mujoco.Renderer(env.model, height=480, width=640)
    render = True
    frames = []

    # 4. Run rollouts
    for vid in range(40):
        env.reset()
        
        # Assuming you will add a reset method to clear previous Riccati gains/nominal trajectories
        if hasattr(controller, 'reset'):
            controller.reset() 
            
        print(f"--- Starting Episode {vid + 1} ---")
        print(f"Initial qpos: {env.data.qpos}")
        
        state = env.get_state()
        total_cost = 0.0 
        
        for t in range(500):
            # Assuming your completed iLQR will have an MPC-style plan_step method
            action, info = controller.plan_step(state)
            
            # Step the environment
            obs, cost, done, _ = env.step(action)
            total_cost += cost
            state = env.get_state()

            if render:
                renderer.update_scene(env.data)
                frames.append(renderer.render().copy())

            # Logging
            if t % 100 == 0:
                print(
                    f"step={t:4d}  step_cost={cost:.2f}  "
                    f"shoulder={env.data.qpos[0]:.2f}  elbow={env.data.qpos[1]:.2f}"
                )

        print(f"Episode {vid + 1} completed with total cost: {total_cost:.2f}\n")
        
    video_path = "ilqr_acrobot.mp4"
    print(f"Saving video to {video_path}...")
    imageio.mimsave(video_path, frames, fps=30 * 5)
    print("Done! You can now watch the iLQR agent.")

if __name__ == "__main__":
    main()
