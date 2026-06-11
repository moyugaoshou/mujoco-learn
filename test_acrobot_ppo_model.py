import time

import mujoco.viewer
from stable_baselines3 import PPO

from env.acrobot_env import AcrobotSwingupEnv


def main():
    env = AcrobotSwingupEnv()

    model = PPO.load("ppo_acrobot_swingup_unfolded8")

    obs, info = env.reset()

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        for step in range(30000):
            if not viewer.is_running():
                break

            action, _ = model.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, info = env.step(action)

            viewer.sync()
            time.sleep(env.model.opt.timestep)

            if step % 100 == 0:
                print(
                    f"step={step}, "
                    f"time={info['time']:.3f}, "
                    f"theta1={info['theta1']:.4f}, "
                    f"theta2={info['theta2']:.4f}, "
                    f"theta1_dot={info['theta1_dot']:.4f}, "
                    f"theta2_dot={info['theta2_dot']:.4f}, "
                    f"tip_z={info['tip_z']:.4f}, "
                    f"height_score={info['height_score']:.4f}, "
                    f"fold_score={info['fold_score']:.4f}, "
                    f"target_pose_score={info['target_pose_score']:.4f}, "
                    f"high_stable_steps={info['high_stable_steps']}, "
                    f"reward={reward:.4f}, "
                    f"action={action}"
                )

            if terminated or truncated:
                print("一轮 episode 结束，环境 reset")
                obs, info = env.reset()

    env.close()


if __name__ == "__main__":
    main()
