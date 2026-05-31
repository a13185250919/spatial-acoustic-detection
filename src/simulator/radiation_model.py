"""
声源辐射模型

包含：
1. 源频谱 S(f)：三个共振峰（Helmholtz / 面板主共振 / 高频辐射峰）
2. 指向性函数 D(θ, φ, f)：一阶球谐组合心形指向性

参考《模拟原始测量数据生成技术指导书》
"""
import numpy as np
from scipy.signal import freqz, lfilter, butter


class RadiationModel:
    """乐器声源辐射模型"""

    def __init__(self, fs: int = 48000):
        """
        参数：
            fs: 采样率（Hz）
        """
        self.fs = fs
        # 三个共振峰配置 [中心频率(Hz), 品质因数Q]
        self.resonance_peaks = [
            (280.0, 8.0),    # Helmholtz 空气共振
            (500.0, 12.0),   # 面板主共振
            (2500.0, 6.0),   # 高频辐射峰
        ]
        # 指向性参数
        self.alpha_max = 0.85      # 最大方向性增益
        self.f_directivity = 2000.0  # 指向性转折频率（Hz）

    def design_peak_filter(self, f0: float, Q: float):
        """
        设计数字谐振器（二阶带通），峰值在 f0

        参数：
            f0: 中心频率（Hz）
            Q: 品质因数

        返回：
            (b, a):滤波器系数
        """
        w0 = 2 * np.pi * f0 / self.fs
        alpha = np.sin(w0) / (2 * Q)

        b0 = alpha
        b1 = 0.0
        b2 = -alpha
        a0 = 1.0 + alpha
        a1 = -2.0 * np.cos(w0)
        a2 = 1.0 - alpha

        b = np.array([b0, b1, b2]) / a0
        a = np.array([1.0, a1 / a0, a2 / a0])
        return b, a

    def build_source_spectrum(self) -> tuple:
        """
        构建乐器源频谱 S(f)

        由三个共振峰级联组成，经归一化使通带峰值接近 0 dB。

        返回：
            (b, a): 级联滤波器系数
        """
        # 级联三个共振峰
        b_total = np.array([1.0])
        a_total = np.array([1.0])

        for f0, Q in self.resonance_peaks:
            b_i, a_i = self.design_peak_filter(f0, Q)
            b_total = np.convolve(b_total, b_i)
            a_total = np.convolve(a_total, a_i)

        # 归一化
        w, h = freqz(b_total, a_total, worN=4096)
        peak_gain = np.max(np.abs(h))
        b_total /= peak_gain

        # 加高通滤波（30 Hz），移除极低频直流
        b_hp, a_hp = butter(2, 30 / (self.fs / 2), btype='high')
        b_total = np.convolve(b_total, b_hp)
        a_total = np.convolve(a_total, a_hp)

        return b_total, a_total

    def directivity_factor(self, theta_deg: float, freq: float) -> float:
        """
        计算单个方向在给定频率下的指向性增益

        模型：一阶球谐组合（单极子 + 偶极子）
        D(θ, f) = 1 + α(f)·cos(θ)

        参数：
            theta_deg: 偏离正前方（+X轴）的角度（度）
            freq: 频率（Hz）

        返回：
            指向性增益（无量纲）
        """
        alpha = self.alpha_max * min(freq / self.f_directivity, 1.0)
        theta_rad = np.radians(theta_deg)
        return 1.0 + alpha * np.cos(theta_rad)

    def directivity_array(self, theta_deg_arr: np.ndarray,
                          freq_arr: np.ndarray) -> np.ndarray:
        """
        批量计算多方向多频率指向性增益

        参数：
            theta_deg_arr: 方向角数组（度），shape (N_dirs,)
            freq_arr: 频率数组（Hz），shape (N_freq,)

        返回：
            D: shape (N_freq, N_dirs)，各频率各方向的指向性增益
        """
        alpha_arr = self.alpha_max * np.minimum(
            freq_arr / self.f_directivity, 1.0
        )
        # alpha_arr: (N_freq, 1)
        # cos_theta: (1, N_dirs)
        cos_theta = np.cos(np.radians(theta_deg_arr))
        D = 1.0 + alpha_arr[:, np.newaxis] * cos_theta[np.newaxis, :]
        return D

    def apply_radiation(self, source_spectrum: np.ndarray,
                       distances: np.ndarray,
                       theta_deg_arr: np.ndarray,
                       freq_arr: np.ndarray) -> np.ndarray:
        """
        应用辐射模型：距离衰减 × 指向性 × 相位延迟

        参数：
            source_spectrum: 源频谱（复数），shape (N_freq,)
            distances: 各传声器距离（m），shape (N_dirs,)
            theta_deg_arr: 各传声器仰角（度），shape (N_dirs,)
            freq_arr: 频率数组（Hz），shape (N_freq,)

        返回：
            H: shape (N_freq, N_dirs)，各通道各频率的复数频率响应
        """
        c = 343.0  # 声速 m/s
        n_freq = len(freq_arr)
        n_dirs = len(theta_deg_arr)

        # 距离衰减
        attenuation = 1.0 / distances[np.newaxis, :]  # (1, N_dirs)

        # 指向性增益
        D = self.directivity_array(theta_deg_arr, freq_arr)  # (N_freq, N_dirs)

        # 相位延迟：exp(-j·2πf·r/c)
        tau = distances / c  # (N_dirs,)
        phase_shift = -2j * np.pi * freq_arr[:, np.newaxis] * tau[np.newaxis, :]
        delay_phase = np.exp(phase_shift)

        # 合成：S(f) × 衰减 × 指向性 × 相位
        H = source_spectrum[:, np.newaxis] * attenuation * D * delay_phase

        return H