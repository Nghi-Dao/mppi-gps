"""
iLQR-GPS: Guided Policy Search using iLQR as the Teacher.
Based on Levine & Koltun (2013).
"""

import numpy as np
import torch
import mujoco
import mediapy as media
from pathlib import Path

from src.envs.acrobot import Acrobot
from src.gps.ilqr import iLQR, iLQRConfig
from src.utils.config import PolicyConfig
from src.policy.gaussian_policy import GaussianPolicy

def main():
    # 1. Setup Environment
    env = Acrobot()
    env.model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER

    # 2. Setup the Teacher (iLQR)
    ilqr_cfg = iLQRConfig(max_iters=50, tol=1e-6)
    teacher = iLQR(env, ilqr_cfg)
    
    # 3. Setup the Student (Neural Network Policy)
    policy_cfg = PolicyConfig(lr=1e-3)
    policy = GaussianPolicy(obs_dim=4, act_dim=1, cfg=policy_cfg)
    
    # Setup rendering
    renderer = mujoco.Renderer(env.model, height=480, width=640)
    Path("checkpoints").mkdir(exist_ok=True)
    
    # GPS Hyperparameters
    num_iterations = 10
    episodes_per_iter = 5
    episode_len = 500  # iLQR Optimization Horizon
    
    print("--- Starting iLQR-GPS Training ---")
    
    for iteration in range(num_iterations):
        print(f"\n=== GPS Iteration {iteration + 1}/{num_iterations} ===")
        
        iter_obs = []
        iter_acts = []
        
        for ep in range(episodes_per_iter):
            env.reset()
            initial_state = env.get_state()
            
            # --- A. STUDENT GENERATES NOMINAL TRAJECTORY ---
            # iLQR needs a starting guess. We use the Student's current policy.
            nominal_actions = np.zeros((episode_len, policy.act_dim))
            nominal_obs = np.zeros((episode_len, policy.obs_dim))
            
            curr_state = initial_state
            for t in range(episode_len):
                obs = env._get_obs()
                nominal_obs[t] = obs
                
                with torch.no_grad():
                    obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                    mu, _ = policy(obs_tensor)
                    action = mu.numpy()[0]
                
                nominal_actions[t] = action
                env.step(action)
            
            # --- B. TEACHER OPTIMIZES TRAJECTORY (The iLQR Pass) ---
            # Reset env to initial state so iLQR can plan from the beginning
            env.set_state(initial_state)
            
            # NOTE: Your iLQR class will need to implement this method!
            # It should run the Forward/Backward passes and return the optimized 
            # sequence of states and actions, constrained by the nominal_actions (Prior).
            opt_obs, opt_actions, cost = teacher.optimize_trajectory(
                initial_state=initial_state,
                nominal_actions=nominal_actions,
                horizon=episode_len
            )
            
            print(f"  Ep {ep+1} | iLQR Trajectory Cost: {cost:.2f}")
            
            # Collect data for the Student
            iter_obs.append(opt_obs)
            iter_acts.append(opt_actions)
            
            # Render the last episode's optimized trajectory
            if ep == episodes_per_iter - 1:
                frames = []
                env.set_state(initial_state)
                for t in range(episode_len):
                    env.step(opt_actions[t])
                    if t % 2 == 0:
                        renderer.update_scene(env.data)
                        frames.append(renderer.render().copy())
                
                vid_name = f"ilqr_gps_iter{iteration+1}.mp4"
                media.write_video(vid_name, frames, fps=int(0.5/env._dt))
        
        # --- C. DISTILLATION: TRAIN THE STUDENT ---
        # Stack all optimized trajectories from this iteration
        obs_batch = np.vstack(iter_obs)
        act_batch = np.vstack(iter_acts)
        
        # Supervised learning step
        # iLQR doesn't use sampling weights like MPPI, so we just use uniform weights (1.0)
        weights_batch = np.ones(obs_batch.shape[0])
        
        loss = policy.train_weighted(obs_batch, act_batch, weights_batch)
        print(f"-> Iteration {iteration+1} | Supervised Loss: {loss:.4f}")
        
        # Save Checkpoint
        ckpt_path = f"checkpoints/ilqr_gps_acrobot_iter{iteration+1}.pt"
        torch.save(policy.state_dict(), ckpt_path)

if __name__ == "__main__":
    main()
