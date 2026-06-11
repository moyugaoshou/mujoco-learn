from stable_baselines3 import PPO
import mujoco.viewer
import time
from env.cartpole_env import CartPoleSwingupEnv


def main():
    env = CartPoleSwingupEnv()

    model = PPO.load("ppo_cartpole_swingup_capture_best")

    obs, info = env.reset()

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        for step in range(40000):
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
                    f"x={info['x']:.4f}, "
                    f"x_dot={info['x_dot']:.4f}, "
                    f"theta={info['theta']:.4f}, "
                    f"theta_dot={info['theta_dot']:.4f}, "
                    f"angle_error={info['angle_error']:.4f}, "
                    f"reward={reward:.4f}, "
                    f"action={action}"
                )

            if terminated or truncated:
                print("一轮 episode 结束，环境 reset")
                obs, info = env.reset()

    env.close()


if __name__ == "__main__":
    main()