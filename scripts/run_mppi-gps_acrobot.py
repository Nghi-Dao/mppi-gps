"""
MPPI-GPS: Guided Policy Search using MPPI as the Teacher.
Trains a Neural Network (GaussianPolicy) online by matching MPPI's weighted trajectories.
"""

import numpy as np
import torch
import mujoco
import mediapy as media
from pathlib import Path

from src.envs.acrobot import Acrobot
from src.mppi.mppi import MPPI
from src.utils.config import MPPIConfig, PolicyConfig
from src.policy.gaussian_policy import GaussianPolicy

def main():
    # 1. Setup Environment
    env = Acrobot()
    
    # 2. Setup the Teacher (MPPI)
    mppi_cfg = MPPIConfig.load("acrobot")
    teacher = MPPI(env, mppi_cfg)
    
    # 3. Setup the Student (Neural Network Policy)
    # Acrobot observation is 4D (qpos=2, qvel=2), action is 1D
    policy_cfg = PolicyConfig(lr=1e-3)
    policy = GaussianPolicy(obs_dim=4, act_dim=1, cfg=policy_cfg)
    
    # Setup rendering and checkpoints
    renderer = mujoco.Renderer(env.model, height=480, width=640)
    Path("checkpoints").mkdir(exist_ok=True)
    
    # GPS Hyperparameters
    num_iterations = 10        # Outer loop: How many full cycles to run
    episodes_per_iter = 3      # Middle loop: How many trajectories to collect per cycle
    episode_len = 500          # Inner loop: Timesteps per episode
    
    print("--- Starting MPPI-GPS Online Distillation ---")
    
    for iteration in range(num_iterations):
        print(f"\n=== GPS Iteration {iteration + 1}/{num_iterations} ===")
        
        for ep in range(episodes_per_iter):
            env.reset()
            teacher.reset()
            state = env.get_state()
            
            ep_cost = 0.0
            ep_loss = 0.0
            frames = []
            
            # Decide if we render this episode (render the last episode of each iteration)
            render_this_ep = (ep == episodes_per_iter - 1)
            
            for t in range(episode_len):
                obs = env._get_obs()
                
                # --- B. TEACHER PLANS (Anchored to Student) ---
                # Pass the student's idea to MPPI so it searches *around* the student's capabilities
                action, info = teacher.plan_step(state) #, prior_mean=prior_mean)
                
                # --- C. STEP ENVIRONMENT ---
                _, cost, done, _ = env.step(action)
                ep_cost += cost
                state = env.get_state()
                
                if render_this_ep and t % 2 == 0:  # capture every 2nd frame for video length
                    renderer.update_scene(env.data)
                    frames.append(renderer.render().copy())
                
                # --- D. EXTRACT DATA & TRAIN STUDENT ---
                data = teacher.get_rollout_data()
                
                # 1. Extract observation sequence from MuJoCo's full physics state.
                # mjSTATE_FULLPHYSICS puts time at index 0, followed by qpos and qvel.
                # So indices 1 to 5 correspond to our 4D observation!
                obs_seq = data["states"][:, :, 1 : 1 + policy.obs_dim] # (K, H, obs_dim)
                act_seq = data["actions"]                              # (K, H, act_dim)
                weights = data["weights"]                              # (K,)
                
                # 2. Flatten the K and H dimensions so we can train on all imagined states at once
                # This gives us K * H samples per timestep (massive data efficiency!)
                obs_batch = obs_seq.reshape(-1, policy.obs_dim)
                act_batch = act_seq.reshape(-1, policy.act_dim)
                
                # 3. The weights apply to the whole trajectory, so we duplicate them H times
                weight_batch = np.repeat(weights, teacher.H)
                
                # 4. Supervised Distillation Step (Loss = Weighted Negative Log-Likelihood)
                step_loss = policy.train_weighted(obs_batch, act_batch, weight_batch)
                ep_loss += step_loss
                
            # Logging episode results
            avg_loss = ep_loss / episode_len
            print(f"  Ep {ep+1} | Total Cost: {ep_cost:.2f} | Avg SL Loss: {avg_loss:.4f}")
            
            # Save Video
            if render_this_ep and frames:
                vid_name = f"mppi_gps_iter{iteration+1}_ep{ep+1}.mp4"
                media.write_video(vid_name, frames, fps=int(0.5/env._dt))
                print(f"  -> Saved video to {vid_name}")
                
        # Save Student Checkpoint after each iteration
        ckpt_path = f"checkpoints/mppi_gps_acrobot_iter{iteration+1}.pt"
        torch.save(policy.state_dict(), ckpt_path)
        print(f"  -> Saved Policy Checkpoint to {ckpt_path}")

    print("\nTraining Complete! You successfully trained a Neural Network with MPPI.")

if __name__ == "__main__":
    main()
