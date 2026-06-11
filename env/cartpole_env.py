import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco


class CartPoleSwingupEnv(gym.Env):
    def __init__(self):
        super().__init__()

        self.model = mujoco.MjModel.from_xml_path("models/cartpole.xml")
        self.data = mujoco.MjData(self.model)

        # 动作：小车水平推力
        self.action_space = spaces.Box(
            low=-40.0,
            high=40.0,
            shape=(1,),
            dtype=np.float32
        )

        # 观测：[x, x_dot, cos(theta), sin(theta), theta_dot]
        self.observation_space = spaces.Box(
            low=np.array([-3.6, -20.0, -1.0, -1.0, -20.0], dtype=np.float32),
            high=np.array([3.6, 20.0, 1.0, 1.0, 20.0], dtype=np.float32),
            dtype=np.float32
        )

        self.max_time = 8.0
        self.x_limit = 3.3

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.stable_steps = 0

        mujoco.mj_resetData(self.model, self.data)

        # qpos[0] = 小车位置 x
        # qpos[1] = 摆杆角度 theta
        self.data.qpos[0] = self.np_random.uniform(low=-0.05, high=0.05)
        self.data.qpos[1] = self.np_random.uniform(low=-0.2, high=0.2)

        # qvel[0] = 小车速度 x_dot
        # qvel[1] = 摆杆角速度 theta_dot
        self.data.qvel[0] = self.np_random.uniform(low=-0.05, high=0.05)
        self.data.qvel[1] = self.np_random.uniform(low=-0.1, high=0.1)

        mujoco.mj_forward(self.model, self.data)

        obs = self._get_obs()
        info = {}

        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)

        self.data.ctrl[0] = float(action[0])

        mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()

        x = float(self.data.qpos[0])
        theta = float(self.data.qpos[1])
        x_dot = float(self.data.qvel[0])
        theta_dot = float(self.data.qvel[1])

        angle_error = self._angle_normalize(theta - np.pi)
        dt = self.model.opt.timestep

        upright_score = (np.cos(angle_error) + 1.0) / 2.0

        center_score = np.exp(-0.8 * x ** 2)
        cart_slow_score = np.exp(-0.08 * x_dot ** 2)
        pole_slow_score = np.exp(-0.12 * theta_dot ** 2)

        stable_score = (
            upright_score
            * center_score
            * cart_slow_score
            * pole_slow_score
        )

        reward = 0.0

        # 1. 越接近倒立越好
        reward += 2.0 * upright_score

        # 2. 顶部稳定奖励：必须同时顶部、中心、低速
        reward += 18.0 * stable_score

        # 3. 下方阶段鼓励摆杆动起来，避免“不动保命”
        if upright_score < 0.7:
            reward += 0.02 * abs(theta_dot)

        # # 4. 基础约束
        # reward -= 0.05 * x ** 2
        # reward -= 0.01 * x_dot ** 2

        # # 5. 接近顶部后才更强惩罚角速度
        # reward -= (0.005 + 0.08 * upright_score) * theta_dot ** 2

        # upright_gate = upright_score ** 4

        reward -= 0.04 * x ** 2
        reward -= 0.008  * x_dot ** 2
        reward -= 0.006  * theta_dot ** 2

        # 5. 只在接近顶部时加强刹车
        if abs(angle_error) < 0.6:
            reward -= 0.35 * theta_dot ** 2
            reward -= 0.10 * x_dot ** 2
            reward -= 0.10 * x ** 2

        # 6. 动作惩罚先放轻
        reward -= 0.00001 * float(action[0]) ** 2

        # 7. 软边界惩罚
        boundary_start = 2.3
        if abs(x) > boundary_start:
            reward -= 15.0 * (abs(x) - boundary_start) ** 2

        # 8. 超过 x_limit 后加重惩罚，但仍不提前终止
        if abs(x) > self.x_limit:
            reward -= 30.0 * (abs(x) - self.x_limit) ** 2

        # 顶部捕获区：只有接近顶部且速度小，才给高奖励
        top_capture_score = (
            np.exp(-20.0 * angle_error ** 2)
            * np.exp(-1.2 * theta_dot ** 2)
            * np.exp(-0.4 * x_dot ** 2)
            * np.exp(-0.8 * x ** 2)
        )

        reward += 20.0 * top_capture_score

        # 接近顶部后，强制要求摆杆减速
        if abs(angle_error) < 0.35:
            reward -= 1.5 * theta_dot ** 2
            reward -= 0.30 * x_dot ** 2
            reward -= 2.0 * angle_error ** 2

        # 真正稳定倒立奖励
        stable_now = (
            abs(angle_error) < 0.15
            and abs(theta_dot) < 0.5
            and abs(x) < 1.0
        )

        if stable_now:
            self.stable_steps += 1
            reward += 15.0
            reward += min(self.stable_steps, 500) * 0.02
        else:
            if self.stable_steps > 100:
                reward -= 10.0
            self.stable_steps = 0

        # 9. 不再给无条件存活奖励
        reward = reward * dt

        out_of_bounds = abs(x) > self.x_limit

        terminated = False
        truncated = self.data.time >= self.max_time
        

        info = {
            "x": x,
            "x_dot": x_dot,
            "theta": theta,
            "theta_dot": theta_dot,
            "angle_error": angle_error,
            "ctrl": float(self.data.ctrl[0]),
            "time": float(self.data.time),
            "out_of_bounds": out_of_bounds,
        }
        return obs, float(reward), terminated, truncated, info

    def _get_obs(self):
        x = float(self.data.qpos[0])
        theta = float(self.data.qpos[1])
        x_dot = float(self.data.qvel[0])
        theta_dot = float(self.data.qvel[1])

        x = np.clip(x, -3.6, 3.6)
        x_dot = np.clip(x_dot, -20.0, 20.0)
        theta_dot = np.clip(theta_dot, -20.0, 20.0)

        obs = np.array(
            [
                x,
                x_dot,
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