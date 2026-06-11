from env.acrobot_env import AcrobotSwingupEnv


env = AcrobotSwingupEnv()

obs, info = env.reset()
episode_id = 1
episode_step = 0

for global_step in range(10000):
    action = env.action_space.sample()

    obs, reward, terminated, truncated, info = env.step(action)

    episode_step += 1

    if global_step % 100 == 0:
        print(
            f"global_step={global_step}, "
            f"episode={episode_id}, "
            f"episode_step={episode_step}, "
            f"time={info['time']:.3f}, "
            f"theta1={info['theta1']:.4f}, "
            f"theta2={info['theta2']:.4f}, "
            f"theta1_dot={info['theta1_dot']:.4f}, "
            f"theta2_dot={info['theta2_dot']:.4f}, "
            f"tip_z={info['tip_z']:.4f}, "
            f"height_score={info['height_score']:.4f}, "
            f"reward={reward:.4f}"
        )

    if terminated or truncated:
        print("一轮 episode 结束，环境 reset")
        obs, info = env.reset()
        episode_id += 1
        episode_step = 0

env.close()