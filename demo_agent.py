import argparse
import numpy as np
from carla_env import CarlaEnv
from env.curriculum import CurriculumEnv
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv
import time


def make_demo_env(camera_width=1280, camera_height=768):
    def _init():
        base_env = CarlaEnv(
            num_npcs=1,
            frame_skip=8,
            visualize=True,
            camera_width=camera_width,
            camera_height=camera_height
        )
        env = CurriculumEnv(base_env, max_level=3)
        return env
    return _init


def demo_agent(model_path, episodes=5, camera_width=1280, camera_height=768):
    env = DummyVecEnv([make_demo_env(camera_width, camera_height)])
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SAC.load(model_path, env=env, device=device)
    print(f"Loaded model from {model_path}")
    for ep in range(episodes):
        obs = env.reset()
        done = False
        total_reward = 0
        step = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            total_reward += reward
            step += 1
            time.sleep(0.03)  # Để quan sát mượt hơn
        print(f"Episode {ep+1}: Reward = {total_reward[0]:.2f}, Steps = {step}")
    print("Demo completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Demo trained SAC agent in CARLA with visualization")
    parser.add_argument("--model", type=str, required=True, help="Path to trained SAC model (zip file)")
    parser.add_argument("--episodes", type=int, default=5, help="Number of demo episodes")
    parser.add_argument("--camera_width", type=int, default=1280, help="Camera width for visualization")
    parser.add_argument("--camera_height", type=int, default=768, help="Camera height for visualization")
    args = parser.parse_args()
    demo_agent(args.model, args.episodes, args.camera_width, args.camera_height) 