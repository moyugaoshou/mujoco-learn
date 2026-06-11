from env.pendulum_env import PendulumMujocoEnv


env = PendulumMujocoEnv()

obs, info = env.reset()

for step in range(3000):
    action = env.action_space.sample()

    obs, reward, terminated, truncated, info = env.step(action)

    print(
        f"step={step}, "
        f"obs={obs}, "
        f"reward={reward:.4f}, "
        f"terminated={terminated}, "
        f"truncated={truncated},"
        f"angle_error={info['angle_error']:.4f}"
    )

    if terminated or truncated:
        print("一轮 episode 结束，环境 reset")
        obs, info = env.reset()

env.close()