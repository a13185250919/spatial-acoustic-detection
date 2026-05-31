"""
指向性提取模块

功能：
1. 从FRF矩阵提取各频带的指向性数据
2. 将三维坐标转换为方位角/仰角
3. 支持分频带指向性分析

参考《乐器空间性声学检测详细技术书》DirectivityPlotter 类设计
"""
import numpy as np
from config.array_config import ArrayConfig


class DirectivityExtractor:
    """
    指向性数据提取器

    将FRF矩阵按角度分组，计算各方向的声压级（dB）
    """

    def __init__(self, mic_positions: np.ndarray,
                 fs: int = 48000):
        """
        参数：
            mic_positions — 传声器三维坐标，shape (N_channels, 3)，单位 m
            fs           — 采样率（Hz）
        """
        self.mic_positions = mic_positions
        self.fs = fs
        self.n_channels = mic_positions.shape[0]

        # 计算各传声器方位角和仰角
        self.radii = np.linalg.norm(mic_positions, axis=1)
        self.azimuth_deg = np.degrees(
            np.arctan2(mic_positions[:, 1], mic_positions[:, 0])
        )
        # 仰角：与+Z轴夹角
        cos_el = mic_positions[:, 2] / (self.radii + 1e-12)
        cos_el = np.clip(cos_el, -1.0, 1.0)
        self.elevation_deg = np.degrees(np.arccos(cos_el))

    def extract_bands(self, frf_matrix: np.ndarray,
                      freq_vector: np.ndarray,
                      bands: list = None) -> dict:
        """
        提取指定频带的指向性数据

        参数：
            frf_matrix   — FRF矩阵，shape (N_freq, N_channels)
            freq_vector — 频率轴，shape (N_freq,)
            bands       — 频带列表，默认 [(200,400),(500,1000),(1000,2000),(2000,4000),(4000,8000)]

        返回：
            directivity: {频带名: levels_db}，levels_db shape (N_channels,)
        """
        if bands is None:
            bands = [
                (20, 100),
                (100, 500),
                (200, 400),
                (500, 1000),
                (1000, 2000),
                (2000, 4000),
                (4000, 8000),
                (8000, 16000),
            ]

        result = {}
        for f_low, f_high in bands:
            idx = (freq_vector >= f_low) & (freq_vector <= f_high)
            if idx.sum() == 0:
                continue
            # 取该频带内 FRF 幅值的平均
            magnitude = np.abs(frf_matrix[idx, :])
            mean_mag = np.mean(magnitude, axis=0)
            # 归一化到 0 dB（以最大值为参考0dB）
            levels_db = 20 * np.log10(mean_mag / (mean_mag.max() + 1e-12) + 1e-12)
            result[f"{f_low}-{f_high}Hz"] = levels_db

        return result

    def extract_azimuthal_slice(self, frf_matrix: np.ndarray,
                                 freq_vector: np.ndarray,
                                 f_low: float, f_high: float,
                                 elevation_tolerance: float = 10.0) -> dict:
        """
        提取赤道平面切片（仰角≈90°）的方位指向性

        参数：
            frf_matrix        — FRF矩阵
            freq_vector      — 频率轴
            f_low, f_high    — 频带范围
            elevation_tolerance — 仰角容差（°），默认±10°

        返回：
            {azimuth_deg: levels_db}
        """
        idx_band = (freq_vector >= f_low) & (freq_vector <= f_high)
        if idx_band.sum() == 0:
            return {}

        mean_mag = np.mean(np.abs(frf_matrix[idx_band, :]), axis=0)
        levels_db = 20 * np.log10(mean_mag / (mean_mag.max() + 1e-12) + 1e-12)

        # 筛选赤道平面附近（仰角在 80°~100° 范围内）
        mask = (self.elevation_deg > (90.0 - elevation_tolerance)) & \
               (self.elevation_deg < (90.0 + elevation_tolerance))

        az = self.azimuth_deg[mask]
        lv = levels_db[mask]

        # 按方位角排序
        order = np.argsort(az)
        return dict(zip(az[order].astype(int), lv[order]))

    def full_directivity_sphere(self, frf_matrix: np.ndarray,
                                 freq_vector: np.ndarray,
                                 f_low: float, f_high: float) -> dict:
        """
        提取全空间指向性数据（用于3D球图）

        返回：
            dict: {
                'azimuth': azimuth_arr,
                'elevation': elevation_arr,
                'levels_db': levels_db_arr
            }
        """
        idx_band = (freq_vector >= f_low) & (freq_vector <= f_high)
        if idx_band.sum() == 0:
            return {}

        mean_mag = np.mean(np.abs(frf_matrix[idx_band, :]), axis=0)
        levels_db = 20 * np.log10(mean_mag / (mean_mag.max() + 1e-12) + 1e-12)

        return {
            'azimuth': self.azimuth_deg,
            'elevation': self.elevation_deg,
            'levels_db': levels_db,
        }