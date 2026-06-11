from env.cartpole_env import CartPoleSwingupEnv


env = CartPoleSwingupEnv()

obs, info = env.reset()
episode_id = 1
episode_step = 0

for global_step in range(5000):
    action = env.action_space.sample()

    obs, reward, terminated, truncated, info = env.step(action)

    episode_step += 1

    if global_step % 100 == 0:
        print(
            f"global_step={global_step}, "
            f"episode={episode_id}, "
            f"episode_step={episode_step}, "
            f"time={info['time']:.3f}, "
            f"x={info['x']:.4f}, "
            f"theta={info['theta']:.4f}, "
            f"theta_dot={info['theta_dot']:.4f}, "
            f"angle_error={info['angle_error']:.4f}, "
            f"upright={info['upright_score']:.3f}, "
            f"stable_bonus={info['stable_bonus']:.3f}, "
            f"reward={reward:.4f}, "
            f"ctrl={info['ctrl']:.4f}, "
            f"terminated={terminated}, "
            f"truncated={truncated}"
        )

    if terminated or truncated:
        print(
            "一轮 episode 结束，环境 reset: "
            f"reason={info['end_reason']}, "
            f"x={info['x']:.4f}, "
            f"time={info['time']:.3f}, "
            f"terminated={terminated}, "
            f"truncated={truncated}"
        )
        obs, info = env.reset()
        episode_id += 1
        episode_step = 0

env.close()
