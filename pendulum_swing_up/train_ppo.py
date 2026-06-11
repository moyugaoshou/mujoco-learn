from stable_baselines3 import PPO
from env.pendulum_env import PendulumMujocoEnv


env = PendulumMujocoEnv()

model = PPO(
    policy="MlpPolicy",
    env=env,
    verbose=1,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    gamma=0.99
)

model.learn(total_timesteps=1000000)

model.save("ppo_mujoco_pendulum_swingup")

env.close()