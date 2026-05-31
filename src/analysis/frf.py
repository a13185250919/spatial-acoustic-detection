"""
频响函数（FRF）分析模块

功能：
1. 计算频响函数 H1 估计器（基于力锤参考信号）
2. 批量计算多通道 FRF 矩阵
3. 提取各频带声压响应

参考《乐器空间性声学检测详细技术书》FRFAnalyzer 类设计
"""
import numpy as np
from scipy import signal


class FRFAnalyzer:
    """
    多通道频响函数分析器

    使用 H1 估计器计算传递函数：
        H1(f) = Pxy(f) / Pxx(f)
    其中 Pxy 为激励-响应互功率谱，Pxx 为激励自功率谱。
    H1 估计器在噪声环境下具有最优性。
    """

    def __init__(self, fs: int = 48000,
                 n_fft: int = 4096,
                 window: str = 'hann',
                 noverlap_ratio: float = 0.5):
        """
        参数：
            fs            — 采样率（Hz）
            n_fft        — FFT 点数，默认 4096
            window       — 窗函数类型，默认 'hann'
            noverlap_ratio — 重叠率，默认 0.5（50%）
        """
        self.fs = fs
        self.n_fft = n_fft
        self.n_overlap = int(n_fft * noverlap_ratio)
        self.window = window

    def compute_frf_single(self, excitation: np.ndarray,
                            response: np.ndarray) -> tuple:
        """
        计算单通道频响函数

        参数：
            excitation — 激励信号（力信号），shape (N_samples,)
            response  — 响应信号（单通道声压），shape (N_samples,)

        返回：
            (frf, freq_vector): frf 为复数频响函数，freq_vector 为频率轴（Hz）
        """
        freq, pxy = signal.csd(
            excitation, response,
            fs=self.fs,
            nperseg=self.n_fft,
            noverlap=self.n_overlap,
            window=self.window
        )
        _, pxx = signal.welch(
            excitation,
            fs=self.fs,
            nperseg=self.n_fft,
            noverlap=self.n_overlap,
            window=self.window
        )
        frf = pxy / (pxx + 1e-12)
        return frf, freq

    def compute_frf_matrix(self, force_signal: np.ndarray,
                             pressure_signals: np.ndarray) -> tuple:
        """
        批量计算多通道频响函数矩阵

        参数：
            force_signal    — 力锤信号，shape (N_samples,)
            pressure_signals — 多通道声压信号，shape (N_samples, N_channels)

        返回：
            (frf_matrix, freq_vector)
            frf_matrix: shape (N_freq, N_channels)，复数
            freq_vector: shape (N_freq,)，单位 Hz
        """
        n_samples, n_channels = pressure_signals.shape
        n_freq = self.n_fft // 2 + 1

        frf_matrix = np.zeros((n_freq, n_channels), dtype=complex)
        freq_vector = None

        for ch in range(n_channels):
            frf, freq_vector = self.compute_frf_single(
                force_signal, pressure_signals[:, ch]
            )
            frf_matrix[:, ch] = frf

        return frf_matrix, freq_vector

    def compute_coherence(self, excitation: np.ndarray,
                          response: np.ndarray) -> tuple:
        """
        计算相干函数（0~1，表示信号质量）

        参数：
            excitation — 激励信号
            response  — 响应信号

        返回：
            (coh, freq): 相干函数和频率轴
        """
        freq, pxy = signal.csd(
            excitation, response,
            fs=self.fs, nperseg=self.n_fft,
            noverlap=self.n_overlap, window=self.window
        )
        _, pxx = signal.welch(
            excitation,
            fs=self.fs, nperseg=self.n_fft,
            noverlap=self.n_overlap, window=self.window
        )
        _, pyy = signal.welch(
            response,
            fs=self.fs, nperseg=self.n_fft,
            noverlap=self.n_overlap, window=self.window
        )
        coh = np.abs(pxy) ** 2 / (pxx * pyy + 1e-12)
        coh = np.clip(coh, 0.0, 1.0)
        return coh, freq

    def band_average_frf(self, frf_matrix: np.ndarray,
                          freq_vector: np.ndarray,
                          band_edges: list) -> dict:
        """
        对FRF矩阵在指定频带内做平均

        参数：
            frf_matrix   — FRF矩阵，shape (N_freq, N_channels)
            freq_vector — 频率轴，shape (N_freq,)
            band_edges  — 频带边界列表，单位Hz，
                           例如 [(20,100), (100,500)]

        返回：
            band_avg: {频带名: 平均FRF数组 shape (N_channels,)}
        """
        result = {}
        for f_low, f_high in band_edges:
            idx = (freq_vector >= f_low) & (freq_vector <= f_high)
            if idx.sum() == 0:
                continue
            avg_frf = np.mean(frf_matrix[idx, :], axis=0)
            result[f"{f_low}-{f_high}Hz"] = avg_frf
        return result