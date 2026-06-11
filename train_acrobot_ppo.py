from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from env.acrobot_env import AcrobotSwingupEnv


def main():
    env = AcrobotSwingupEnv()
    env = Monitor(env)

    model = PPO.load(
        "ppo_acrobot_swingup_unfolded7",
        env=env,
        device="cpu",
        learning_rate=5e-6,
        gamma=0.9995,
        clip_range=0.03,
        target_kl=0.003,
        ent_coef=0.0,
)


    # model = PPO(
    #     policy="MlpPolicy",
    #     env=env,
    #     verbose=1,
    #     learning_rate=2e-4,
    #     n_steps=4096,
    #     batch_size=128,
    #     gamma=0.9995,
    #     gae_lambda=0.95,
    #     clip_range=0.15,
    #     ent_coef=0.02,
    #     vf_coef=0.5,
    #     max_grad_norm=0.5,
    #     target_kl=0.02,
    #     policy_kwargs=dict(
    #         net_arch=[128, 128],
    #         log_std_init=0.0,
    #     ),
    #     device="cpu",
    # )

    # checkpoint_callback = CheckpointCallback(
    #     save_freq=100_000,
    #     save_path="./checkpoints_acrobot_ppo/",
    #     name_prefix="ppo_acrobot"
    # )

    model.learn(
        total_timesteps=50_000,
        reset_num_timesteps=False,
        # callback=checkpoint_callback
    )

    model.save("ppo_acrobot_swingup_unfolded8")

    env.close()


if __name__ == "__main__":
    main()
