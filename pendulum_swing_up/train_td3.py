import numpy as np
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise
from env.pendulum_env import PendulumMujocoEnv


env = PendulumMujocoEnv()

# 动作维度
n_actions = env.action_space.shape[0]

# TD3 是确定性策略，需要加动作噪声用于探索
# 你的动作范围是 [-5, 5]，sigma=0.5 比较合适
action_noise = NormalActionNoise(
    mean=np.zeros(n_actions),
    sigma=0.5 * np.ones(n_actions)
)

policy_kwargs = dict(
    net_arch=[64, 64]
)

model = TD3(
    policy="MlpPolicy",
    env=env,
    learning_rate=3e-4,
    buffer_size=100_000,
    learning_starts=10_000,
    batch_size=256,
    tau=0.005,
    gamma=0.99,
    train_freq=1,
    gradient_steps=1,
    action_noise=action_noise,
    policy_delay=2,
    target_policy_noise=0.2,
    target_noise_clip=0.5,
    policy_kwargs=policy_kwargs,
    verbose=1,
    device="cuda",
)

model.learn(total_timesteps=300000)

model.save("td3_mujoco_pendulum_swingup")

env.close()