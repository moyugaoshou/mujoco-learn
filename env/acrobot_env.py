import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco


class AcrobotSwingupEnv(gym.Env):
    def __init__(self):
        super().__init__()

        self.model = mujoco.MjModel.from_xml_path("models/acrobot.xml")
        self.data = mujoco.MjData(self.model)

        # 动作：肘关节力矩
        self.action_space = spaces.Box(
            low=-8.0,
            high=8.0,
            shape=(1,),
            dtype=np.float32
        )

        # 观测：
        # [cos(theta1), sin(theta1), cos(theta2), sin(theta2), theta1_dot, theta2_dot]
        self.observation_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0, -1.0, -20.0, -20.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0, 20.0, 20.0], dtype=np.float32),
            dtype=np.float32
        )

        self.max_time = 8.0

        # 模型里两根杆都是 0.6 m
        self.link_length = 0.6
        self.base_height = 1.5

        self.min_tip_z = self.base_height - 2 * self.link_length
        self.max_tip_z = self.base_height + 2 * self.link_length

        self.tip_site_id = self.model.site("tip").id

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.high_stable_steps = 0

        mujoco.mj_resetData(self.model, self.data)

        # theta1：肩关节角度，0 表示第一根杆向下
        # theta2：肘关节角度，0 表示第二根杆与第一根杆同向
        self.data.qpos[0] = self.np_random.uniform(low=-0.1, high=0.1)
        self.data.qpos[1] = self.np_random.uniform(low=-0.1, high=0.1)

        self.data.qvel[0] = self.np_random.uniform(low=-0.05, high=0.05)
        self.data.qvel[1] = self.np_random.uniform(low=-0.05, high=0.05)

        mujoco.mj_forward(self.model, self.data)

        obs = self._get_obs()
        info = {}

        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)

        # 只控制肘关节
        self.data.ctrl[0] = float(action[0])

        mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()

        theta1 = float(self.data.qpos[0])
        theta2 = float(self.data.qpos[1])
        theta1_dot = float(self.data.qvel[0])
        theta2_dot = float(self.data.qvel[1])

        tip_z = float(self.data.site_xpos[self.tip_site_id][2])

        dt = self.model.opt.timestep

        # 末端高度归一化，越接近 1 越接近最高点
        height_score = (tip_z - self.min_tip_z) / (self.max_tip_z - self.min_tip_z)
        height_score = np.clip(height_score, 0.0, 1.0)

        theta1_error = self._angle_normalize(theta1 - np.pi)
        theta2_error = self._angle_normalize(theta2)
        shoulder_upright_score = (np.cos(theta1_error) + 1.0) / 2.0
        elbow_extend_score = (np.cos(theta2_error) + 1.0) / 2.0
        fold_score = (1.0 - np.cos(theta2_error)) / 2.0
        target_pose_score = shoulder_upright_score * elbow_extend_score

        # 速度惩罚
        vel_penalty = theta1_dot ** 2 + theta2_dot ** 2

        reward = 0.0

        # 1. 主要目标：末端越高越好
        reward += 6.0 * (height_score - 0.5)

        # Avoid the local optimum where theta2 ~= +/-pi folds the second
        # link upward while the first link stays down.
        reward += 8.0 * target_pose_score
        reward += 3.0 * height_score * elbow_extend_score
        # reward += 1.5 * elbow_extend_score

        # reward -= 6.0 * fold_score

        
        if height_score < 0.70 and fold_score > 0.80:
            reward -= 2.0


        # 2. 末端接近顶部时给更明显奖励
        if height_score > 0.35:
            reward += 3.0 * (height_score - 0.35)

        if height_score > 0.50 and fold_score < 0.4:
            reward += 4.0 * (height_score - 0.50)

        if height_score > 0.70:
            reward += 5.0 * (height_score - 0.70)

        if height_score > 0.85:
            reward += 5.0 * (height_score - 0.85)

        if height_score > 0.95:
            reward += 10.0 * (height_score - 0.95)

        # 3. 低于高位时，允许有速度，鼓励继续甩
        if height_score < 0.80:
            swing_speed = min(abs(theta1_dot) + abs(theta2_dot), 12.0)
            reward += 0.03 * swing_speed * (1.0 - height_score)

        # 3. 接近顶部后，要求速度小一点，避免高速路过
        if height_score > 0.85:
            reward -= 0.08 * vel_penalty

        if height_score > 0.95:
            reward -= 0.15 * vel_penalty


        # 4. 普通速度惩罚，不能太大，否则甩不起来
        reward -= 0.002 * vel_penalty

        # 5. 动作能耗惩罚
        reward -= 0.0002 * float(action[0]) ** 2

        # 6. 真正稳定在顶部附近
        if height_score > 0.95 and abs(theta1_dot) < 0.8 and abs(theta2_dot) < 0.8:
            reward += 8.0
        
        if height_score > 0.98 and abs(theta1_dot) < 0.4 and abs(theta2_dot) < 0.4:
            reward += 15.0

        top_region = (
            height_score > 0.90
            and fold_score < 0.15
            and target_pose_score > 0.80
        )
        low_top_speed = np.exp(-0.5 * vel_penalty)

        if top_region:
            self.high_stable_steps += 1
            reward += 4.0 * low_top_speed
            reward += min(self.high_stable_steps, 500) * 0.01 * low_top_speed
        else:
            if self.high_stable_steps > 150 and height_score < 0.75:
                reward -= 4.0
            self.high_stable_steps = 0

    
        reward = reward * dt

        terminated = False
        truncated = self.data.time >= self.max_time

        info = {
            "theta1": theta1,
            "theta2": theta2,
            "theta1_dot": theta1_dot,
            "theta2_dot": theta2_dot,
            "tip_z": tip_z,
            "height_score": height_score,
            "shoulder_upright_score": shoulder_upright_score,
            "elbow_extend_score": elbow_extend_score,
            "fold_score": fold_score,
            "target_pose_score": target_pose_score,
            "high_stable_steps": self.high_stable_steps,
            "ctrl": float(self.data.ctrl[0]),
            "time": float(self.data.time),
        }

        return obs, float(reward), terminated, truncated, info

    def _get_obs(self):
        theta1 = float(self.data.qpos[0])
        theta2 = float(self.data.qpos[1])
        theta1_dot = float(self.data.qvel[0])
        theta2_dot = float(self.data.qvel[1])

        theta1_dot = np.clip(theta1_dot, -20.0, 20.0)
        theta2_dot = np.clip(theta2_dot, -20.0, 20.0)

        obs = np.array(
            [
                np.cos(theta1),
                np.sin(theta1),
                np.cos(theta2),
                np.sin(theta2),
                theta1_dot,
                theta2_dot,
            ],
            dtype=np.float32
        )

        return obs

    def _angle_normalize(self, x):
        return ((x + np.pi) % (2 * np.pi)) - np.pi

    def close(self):
        pass
