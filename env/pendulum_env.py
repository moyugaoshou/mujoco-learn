import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco


class PendulumMujocoEnv(gym.Env):
    def __init__(self):
        super().__init__()

        self.model = mujoco.MjModel.from_xml_path("models/pendulum.xml")
        self.data = mujoco.MjData(self.model)

        # 动作：电机力矩输入
        self.action_space = spaces.Box(
            low=-5.0,
            high=5.0,
            shape=(1,),
            dtype=np.float32
        )

        # 观测：[cos(theta), sin(theta), theta_dot]
        self.observation_space = spaces.Box(
            low=np.array([-1.0, -1.0, -20], dtype=np.float32),
            high=np.array([1.0, 1.0, 20], dtype=np.float32),
            dtype=np.float32
        )

        self.max_time = 5.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)

        # 给一个随机初始角度和角速度，避免每次都从完全相同状态开始
        self.data.qpos[0] = self.np_random.uniform(low=-0.2, high=0.2)
        self.data.qvel[0] = self.np_random.uniform(low=-0.1, high=0.1)

        mujoco.mj_forward(self.model, self.data)

        obs = self._get_obs()
        info = {}

        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)

        # 限制动作范围
        action = np.clip(action, self.action_space.low, self.action_space.high)

        # 输入 MuJoCo 电机
        self.data.ctrl[0] = float(action[0])

        # 仿真推进一步
        mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()

        theta = float(self.data.qpos[0])
        theta_dot = float(self.data.qvel[0])

        # 目标：摆杆倒立，也就是 theta = pi
        angle_error = self._angle_normalize(theta - np.pi)
        
        dt = self.model.opt.timestep

        # 目标：theta = pi，即倒立位置
        angle_error = self._angle_normalize(theta - np.pi)

        # upright_score: 倒立时为 1，下垂时为 0
        upright_score = (np.cos(angle_error) + 1.0) / 2.0

        reward = 0.0

        # 1. 越接近倒立，奖励越高
        reward += 2.0 * upright_score

        # 2. 角度误差惩罚
        reward -= 0.5 * angle_error ** 2

        # 3. 角速度惩罚：防止高速甩过顶部
        reward -= 0.03 * theta_dot ** 2

        # 4. 动作惩罚：不要太大，否则不敢用力 swing-up
        reward -= 0.0002 * float(action[0]) ** 2

        # 5. 接近倒立区域额外奖励
        if abs(angle_error) < 0.3:
            reward += 2.0

        # 6. 接近倒立且速度较小，额外奖励
        if abs(angle_error) < 0.2 and abs(theta_dot) < 0.5:
            reward += 5.0

        # 乘以 dt，控制总 reward 尺度
        reward = reward * dt * 10
        

        
        terminated = False
        truncated = self.data.time >= self.max_time

        info = {
            "theta": theta,
            "theta_dot": theta_dot,
            "angle_error": angle_error,
            "ctrl": float(self.data.ctrl[0]),
            "time": float(self.data.time),
        }

        return obs, float(reward), terminated, truncated, info

    def _get_obs(self):
        theta = float(self.data.qpos[0])
        theta_dot = float(self.data.qvel[0])

        theta_dot = np.clip(theta_dot, -20.0, 20.0)

        obs = np.array(
            [
                np.cos(theta),
                np.sin(theta),
                theta_dot,
            ],
            dtype=np.float32
        )

        return obs

    def _angle_normalize(self, x):
        return ((x + np.pi) % (2 * np.pi)) - np.pi

    def close(self):
        pass