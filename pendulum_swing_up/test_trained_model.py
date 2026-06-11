from stable_baselines3 import PPO, SAC, TD3
import mujoco.viewer
import time
from env.pendulum_env import PendulumMujocoEnv


def main():
    env = PendulumMujocoEnv()

    # 加载已经训练好的模型
    model_rl = SAC.load("sac_mujoco_pendulum_swingup")

    obs, info = env.reset()

    # 打开 MuJoCo 可视化窗口
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        for step in range(50000):
            if not viewer.is_running():
                break

            # 用训练好的模型预测动作
            action, _ = model_rl.predict(obs, deterministic=True)

            # 环境前进一步
            obs, reward, terminated, truncated, info = env.step(action)

            # 更新可视化窗口
            viewer.sync()

            # 控制播放速度，不然会跑得太快
            time.sleep(env.model.opt.timestep)

            # 打印部分状态，方便观察
            if step % 100 == 0:
                print(
                    f"step={step}, "
                    f"time={info['time']:.3f}, "
                    f"theta={info['theta']:.4f}, "
                    f"theta_dot={info['theta_dot']:.4f}, "
                    f"angle_error={info['angle_error']:.4f}, "
                    f"reward={reward:.4f}, "
                    f"action={action}"
                )

            # 一轮 episode 结束后重置
            if terminated or truncated:
                print("一轮 episode 结束，环境 reset")
                obs, info = env.reset()

    env.close()


if __name__ == "__main__":
    main()