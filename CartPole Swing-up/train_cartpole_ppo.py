from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from env.cartpole_env import CartPoleSwingupEnv


def main():
    env = CartPoleSwingupEnv()
    env = Monitor(env)

    model = PPO.load("ppo_cartpole_swingup_capture_best",
        env=env,
        learning_rate=5e-6,
        gamma=0.9995, 
        clip_range=0.03,
        ent_coef=0.0,
        target_kl=0.003,
        device="cpu"
    )

#     model = PPO(
#         policy="MlpPolicy",
#         env=env,
#         verbose=1,
#         learning_rate=2e-4,
#         n_steps=4096,
#         batch_size=128,
#         gamma=0.995,
#         gae_lambda=0.95,
#         clip_range=0.15,
#         ent_coef=0.002,
#         vf_coef=0.5,
#         max_grad_norm=0.5,
#         target_kl=0.02,
#         policy_kwargs=dict(
#             net_arch=[128, 128],
#             log_std_init=-0.5,
#         ),
#         device="cpu",
# )

    model.learn(total_timesteps=30_000, 
                reset_num_timesteps= False,
                )

    model.save("ppo_cartpole_swingup_capture")

    env.close()


if __name__ == "__main__":
    main()