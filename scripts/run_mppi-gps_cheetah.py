import os
import numpy as np
import torch
import mujoco
import mediapy as media

from src.envs.half_cheetah import HalfCheetah
from src.mppi.mppi import MPPI
from src.utils.config import MPPIConfig, PolicyConfig
from src.policy.gaussian_policy import GaussianPolicy

def main():
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("videos", exist_ok=True)

    env = HalfCheetah()

    mppi_cfg = MPPIConfig(
        K=1024,
        H=20,
        lam=0.025187910703501223,
        noise_sigma=0.35180969970545684,
        adaptive_lam=False
    )
    teacher = MPPI(env, mppi_cfg)

    env.reset()
    sample_state = env.get_state()
    state_dim = sample_state.shape[0]
    act_dim = env.action_dim

    policy_cfg = PolicyConfig(hidden_dims=[64, 64], lr=3e-4, activation="tanh")
    student = GaussianPolicy(state_dim, act_dim, policy_cfg)

    iterations = 40
    episodes_per_iter = 3
    episode_len = 1000

    renderer = mujoco.Renderer(env.model, height=480, width=640)

    # We keep normalization stats, but no cumulative history buffer
    state_mean = np.zeros(state_dim)
    state_std = np.ones(state_dim)

    for iteration in range(iterations):
        print(f"\n=== MPPI-GPS Iteration {iteration+1}/{iterations} ===")
        student.train() 
        
        # Fresh lists for the current iteration ONLY
        iter_states = []
        iter_acts = []
        iter_weights = []

        # --- THE TEACHER EXPLORES ---
        for ep in range(episodes_per_iter):
            env.reset()
            teacher.reset() 
            state = env.get_state()

            ep_cost = 0.0
            frames = []

            for t in range(episode_len):
                # Policy-aware cost penalty (Equation 5)
                prior_fn = lambda s, a: student.log_prob_np((s - state_mean) / state_std, a).sum(axis=1)
                
                action, info = teacher.plan_step(state, prior=prior_fn)

                # --- EQUATION 4: SAMPLE-BASED KL DISTILLATION ---
                # We extract the full distribution of K particles and their weights
                w_k = info["weights"]
                u_k = info["action_samples"]
                
                # To prevent memory explosion, we resample N particles 
                # strictly according to the MPPI probability distribution
                N_samples = 10 
                sampled_indices = np.random.choice(len(w_k), size=N_samples, p=w_k)
                
                for idx in sampled_indices:
                    iter_states.append(state)
                    iter_acts.append(u_k[idx])
                    iter_weights.append(1.0) # Weights are implicitly baked into the resampling frequency

                _, cost, done, _ = env.step(action)
                ep_cost += cost
                state = env.get_state()

                if ep == episodes_per_iter - 1 and t % 2 == 0:
                    renderer.update_scene(env.data)
                    frames.append(renderer.render().copy())

            print(f"  Ep {ep+1} | MPPI Teacher Cost: {ep_cost:.2f}")

            if ep == episodes_per_iter - 1:
                vid_name = f"videos/teacher_mppi_iter{iteration+1}.mp4"
                media.write_video(vid_name, frames, fps=int(0.5 / env._dt))

        # --- DISTILLATION: TRAIN THE STUDENT ---
        state_batch = np.vstack(iter_states)
        act_batch = np.vstack(iter_acts)
        weights_batch = np.array(iter_weights)
        
        # Update normalization on current batch only
        state_mean = state_batch.mean(axis=0)
        state_std = state_batch.std(axis=0) + 1e-8 
        
        norm_state_batch = (state_batch - state_mean) / state_std

        # Heavy bootstrap phase on Iteration 1 to map random weights
        epochs = 500 if iteration == 0 else 100
        total_loss = 0.0

        for epoch in range(epochs):
            # The network is now matching the full MPPI sample distribution!
            loss = student.train_weighted(norm_state_batch, act_batch, weights_batch)
            total_loss += loss

        avg_loss = total_loss / epochs
        print(f"-> Iteration {iteration+1} | Final Supervised Loss: {loss:.4f} | Dataset Size: {len(iter_states)} steps")

        ckpt_path = f"checkpoints/mppi_gps_cheetah_iter{iteration+1}.pt"
        torch.save({
            'model_state_dict': student.state_dict(),
            'state_mean': state_mean,
            'state_std': state_std
        }, ckpt_path)

        # --- THE STUDENT EVALUATION ---
        print(f"-> Evaluating Student Performance...")
        student.eval()
        env.reset()
        state = env.get_state()
        
        student_cost = 0.0
        student_frames = []
        
        for t in range(episode_len):
            norm_state = (state - state_mean) / state_std
            state_tensor = torch.as_tensor(norm_state, dtype=torch.float32).unsqueeze(0)
            
            with torch.no_grad():
                mu, _ = student(state_tensor)
                action = mu.numpy()[0] 
            
            _, cost, _, _ = env.step(action)
            student_cost += cost
            state = env.get_state()
            
            if t % 2 == 0:
                renderer.update_scene(env.data)
                student_frames.append(renderer.render().copy())

        x_pos = env.data.qpos[0]
        print(f"-> Iteration {iteration+1} | Student Eval Cost: {student_cost:.2f} | Distance: {x_pos:.2f}m")
        
        vid_name = f"videos/student_eval_iter{iteration+1}.mp4"
        media.write_video(vid_name, student_frames, fps=int(0.5 / env._dt))

if __name__ == "__main__":
    main()
