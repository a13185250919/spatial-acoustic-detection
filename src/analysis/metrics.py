"""
指向性指数与声功率计算模块

功能：
1. 计算指向性因子 Q
2. 计算指向性指数 DI (dB)
3. 估算辐射声功率谱
4. 逐频率计算指向性指数

参考《乐器空间性声学检测详细技术书》DirectivityMetrics / SoundPowerEstimator 类
"""
import numpy as np


class DirectivityMetrics:
    """指向性参数计算工具"""

    @staticmethod
    def directivity_factor(p_rms: np.ndarray) -> float:
        """
        计算指向性因子 Q

        Q = I_max / I_avg
        其中 I ∝ p^2

        参数：
            p_rms: 各方向声压RMS，shape (N_channels,)

        返回：
            Q值（无量纲）
        """
        intensity = p_rms ** 2
        i_max = np.max(intensity)
        i_avg = np.mean(intensity)
        return i_max / (i_avg + 1e-12)

    @staticmethod
    def directivity_index(p_rms: np.ndarray) -> float:
        """
        计算指向性指数 DI (dB)

        DI = 10 × log10(Q) = Lp_max - Lp_avg

        参数：
            p_rms: 各方向声压RMS

        返回：
            DI值（dB）
        """
        Q = DirectivityMetrics.directivity_factor(p_rms)
        return 10.0 * np.log10(Q + 1e-12)

    @staticmethod
    def spatial_flatness(p_rms: np.ndarray) -> float:
        """
        计算空间平坦度（衡量辐射均匀程度）

        值越接近1表示辐射越均匀

        参数：
            p_rms: 各方向声压RMS

        返回：
            平坦度（0~1）
        """
        intensity = p_rms ** 2
        return np.mean(intensity) / (np.max(intensity) + 1e-12)

    @staticmethod
    def compute_per_frequency(frf_matrix: np.ndarray,
                               freq_vector: np.ndarray) -> np.ndarray:
        """
        逐频率计算指向性指数

        参数：
            frf_matrix   — FRF矩阵，shape (N_freq, N_channels)
            freq_vector — 频率轴，shape (N_freq,)

        返回：
            di_per_freq: shape (N_freq,)，各频率的DI(dB)
        """
        di = np.zeros(len(freq_vector))
        for i in range(len(freq_vector)):
            p_rms = np.abs(frf_matrix[i, :])
            di[i] = DirectivityMetrics.directivity_index(p_rms)
        return di


class SoundPowerEstimator:
    """辐射声功率估算工具"""

    def __init__(self, mic_positions: np.ndarray,
                 rho: float = 1.21, c: float = 343.0):
        """
        参数：
            mic_positions — 传声器坐标，shape (N_channels, 3)，单位 m
            rho           — 空气密度，默认 1.21 kg/m³
            c             — 声速，默认 343 m/s
        """
        self.mic_positions = mic_positions
        self.rho = rho
        self.c = c
        self.distances = np.linalg.norm(mic_positions, axis=1)
        self.r_mean = np.mean(self.distances)

    def estimate_power(self, pressure_rms: np.ndarray) -> tuple:
        """
        基于球面积分估算总辐射声功率

        参数：
            pressure_rms — 各传声器位置声压RMS，shape (N_channels,)

        返回：
            (total_power, Lw_dB): 声功率(W) 和 声功率级(dB ref 1e-12 W)
        """
        intensity = pressure_rms ** 2 / (self.rho * self.c)
        surface_area = 4.0 * np.pi * self.r_mean ** 2
        total_power = surface_area * np.mean(intensity)
        Lw = 10.0 * np.log10(total_power / 1e-12)
        return total_power, Lw

    def estimate_spectrum(self, frf_matrix: np.ndarray,
                          freq_vector: np.ndarray) -> np.ndarray:
        """
        逐频率估算声功率谱

        参数：
            frf_matrix   — FRF矩阵，shape (N_freq, N_channels)
            freq_vector — 频率轴，shape (N_freq,)

        返回：
            Lw_spectrum: shape (N_freq,)，声功率级谱（dB ref 1e-12 W）
        """
        Lw = np.zeros(len(freq_vector))
        for i in range(len(freq_vector)):
            p_rms = np.abs(frf_matrix[i, :])
            _, Lw[i] = self.estimate_power(p_rms)
        return Lw