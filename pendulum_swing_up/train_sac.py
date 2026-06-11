from stable_baselines3 import SAC
from env.pendulum_env import PendulumMujocoEnv


env = PendulumMujocoEnv()

policy_kwargs = dict(
    net_arch=[128, 128]
)

model = SAC(
    policy="MlpPolicy",
    env=env,
    verbose=1,
    learning_rate=5e-4,
    buffer_size=200_000,
    learning_starts=2_000,
    batch_size=256,
    gamma=0.98,
    tau=0.005,
    train_freq=1,
    gradient_steps=4,
    ent_coef=0.2,
    policy_kwargs=policy_kwargs,
    device="cpu",
)

model.learn(total_timesteps=200_000)

model.save("sac_mujoco_pendulum_swingup")

env.close()