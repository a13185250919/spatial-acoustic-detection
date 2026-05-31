"""
数据采集/读取模块

功能：
1. 读取多通道 WAV 文件（力信号 + 声压信号）
2. 读取校准文件（灵敏度）
3. 读取传声器坐标文件
4. 封装为统一的 MeasurementData 对象，供下游模块使用

参考《乐器空间性声学检测详细技术书》MultichannelRecorder 类设计
"""
import os
import numpy as np
import soundfile as sf
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MeasurementData:
    """
    统一测量数据结构体

    属性：
        force_signal     — 力锤/参考信号，shape (N_samples,)
        pressure_signals — 多通道声压信号，shape (N_samples, N_channels)，单位 Pa
        mic_positions    — 传声器三维坐标，shape (N_channels, 3)，单位 m
        sensitivities   — 各通道灵敏度，shape (N_channels,)，单位 mV/Pa
        fs              — 采样率（Hz）
        n_channels      — 传声器数量
        n_samples       — 总采样点数
        source_info     — 数据来源描述字符串
    """
    force_signal: np.ndarray
    pressure_signals: np.ndarray
    mic_positions: np.ndarray
    sensitivities: np.ndarray
    fs: int
    n_channels: int
    n_samples: int
    source_info: str = ""
    # 可选：元数据
    duration: float = 0.0
    azimuth_step: float = 0.0
    num_azimuth_steps: int = 0

    def __post_init__(self):
        if self.duration == 0.0 and self.fs > 0:
            self.duration = self.n_samples / self.fs


class MultichannelReader:
    """
    多通道测量数据读取器

    支持两种输入方式：
    1. 标准4文件目录（模拟数据输出格式）
    2. 单个多通道WAV + 可选分离参数文件

    使用示例：
        reader = MultichannelReader()
        data = reader.load_from_directory("./output/simulated_data")
        print(f"采样率: {data.fs} Hz")
        print(f"通道数: {data.n_channels}")
        print(f"声压RMS: {np.sqrt(np.mean(data.pressure_signals**2)):.4e} Pa")
    """

    def __init__(self, fs: int = 48000):
        """
        参数：
            fs: 期望采样率（Hz），用于验证，默认 48000
        """
        self.fs = fs

    # ---- 标准4文件读取 ----

    def load_from_directory(self, data_dir: str,
                            force_filename: str = "force_signal.wav",
                            pressure_filename: str = "multichannel_recording.wav",
                            positions_filename: str = "mic_positions.csv",
                            cal_filename: str = "calibration.csv") -> MeasurementData:
        """
        从标准目录加载测量数据（4个文件）

        参数：
            data_dir            — 数据目录路径
            force_filename     — 力信号文件名
            pressure_filename  — 多通道声压文件名
            positions_filename  — 坐标文件名
            cal_filename       — 校准文件名

        返回：
            MeasurementData 实例
        """
        def f(path): return os.path.join(data_dir, path)

        # 1. 读取力信号
        force, fs_f = sf.read(f(force_filename))
        if force.ndim > 1:
            force = force[:, 0]  # 多通道取第一通道

        # 2. 读取多通道声压信号
        pressure, fs_p = sf.read(f(pressure_filename))
        if pressure.ndim == 1:
            pressure = pressure.reshape(-1, 1)
        n_samples, n_channels = pressure.shape

        # 3. 读取坐标文件
        positions = self._load_positions(f(positions_filename))

        # 4. 读取校准文件
        sensitivities = self._load_calibration(f(cal_filename))

        # 维度校验
        if positions.shape[0] != n_channels:
            raise ValueError(
                f"坐标文件传声器数量({positions.shape[0]}) "
                f"与声压信号通道数({n_channels})不匹配"
            )
        if sensitivities.shape[0] != n_channels:
            raise ValueError(
                f"校准文件通道数({sensitivities.shape[0]}) "
                f"与声压信号通道数({n_channels})不匹配"
            )

        # 采样率校验
        if fs_f != self.fs:
            print(f"警告：力信号采样率({fs_f} Hz)与期望值({self.fs} Hz)不符")
        if fs_p != self.fs:
            print(f"警告：声压信号采样率({fs_p} Hz)与期望值({self.fs} Hz)不符")

        data = MeasurementData(
            force_signal=force,
            pressure_signals=pressure,
            mic_positions=positions,
            sensitivities=sensitivities,
            fs=self.fs,
            n_channels=n_channels,
            n_samples=n_samples,
            source_info=data_dir,
            duration=n_samples / self.fs,
        )

        return data

    # ---- 单文件读取 ----

    def load_from_wav(self, wav_path: str,
                      force_path: Optional[str] = None) -> MeasurementData:
        """
        从单个多通道WAV文件加载（不加载坐标/校准文件时使用）

        参数：
            wav_path  — 多通道WAV文件路径
            force_path — 可选，力信号WAV路径，None则尝试从同名目录加载

        返回：
            MeasurementData 实例
        """
        pressure, fs_p = sf.read(wav_path)
        if pressure.ndim == 1:
            pressure = pressure.reshape(-1, 1)
        n_samples, n_channels = pressure.shape

        # 尝试读取力信号
        if force_path is not None:
            force, fs_f = sf.read(force_path)
            if force.ndim > 1:
                force = force[:, 0]
        else:
            # 尝试同目录 force_signal.wav
            base_dir = os.path.dirname(wav_path)
            force_file = os.path.join(base_dir, "force_signal.wav")
            if os.path.exists(force_file):
                force, fs_f = sf.read(force_file)
                if force.ndim > 1:
                    force = force[:, 0]
            else:
                raise FileNotFoundError(
                    f"未找到力信号文件，请提供 force_path 参数，"
                    f"或在 {base_dir} 放置 force_signal.wav"
                )

        # 坐标和校准使用默认值（未知时）
        positions = np.zeros((n_channels, 3))
        positions[:, 0] = 1.0  # 假设半径1m在X方向
        sensitivities = np.ones(n_channels) * 50.0  # 假设标称灵敏度50mV/Pa

        data = MeasurementData(
            force_signal=force,
            pressure_signals=pressure,
            mic_positions=positions,
            sensitivities=sensitivities,
            fs=self.fs,
            n_channels=n_channels,
            n_samples=n_samples,
            source_info=wav_path,
            duration=n_samples / self.fs,
        )

        return data

    # ---- 辅助方法 ----

    @staticmethod
    def _load_positions(csv_path: str) -> np.ndarray:
        """
        读取传声器坐标 CSV 文件

        格式：
            mic_id,theta_deg,phi_deg,r_m,x_m,y_m,z_m
            1,-90.00,0.00,1.000,0.000,0.000,-1.000
            ...
        """
        data = np.loadtxt(csv_path, delimiter=',', skiprows=1)
        # 列 [x_m, y_m, z_m] 对应索引 4, 5, 6
        coords = data[:, 4:7]
        return coords

    @staticmethod
    def _load_calibration(csv_path: str) -> np.ndarray:
        """
        读取校准 CSV 文件

        格式：
            Channel,Sensitivity_mV_per_Pa
            1,50.00
            2,49.35
            ...
        """
        data = np.loadtxt(csv_path, delimiter=',', skiprows=1)
        # 列索引1：Sensitivity_mV_per_Pa
        sensitivities = data[:, 1]
        return sensitivities

    def load_with_calibration(self, data_dir: str) -> MeasurementData:
        """
        别名：load_from_directory 的便捷包装
        """
        return self.load_from_directory(data_dir)

    def verify_data(self, data: MeasurementData) -> dict:
        """
        数据完整性验证

        返回：
            包含各项检查结果的字典
        """
        results = {}

        # 1. 力信号非空
        results["力信号非零"] = np.any(data.force_signal != 0)

        # 2. 声压信号非零
        results["声压信号非零"] = np.any(data.pressure_signals != 0)

        # 3. 坐标范围合理（半径在0.1m~5m）
        radii = np.linalg.norm(data.mic_positions, axis=1)
        results["坐标半径合理"] = bool(
            np.all(radii >= 0.1) and np.all(radii <= 5.0)
        )
        results["半径范围"] = f"{radii.min():.2f}m ~ {radii.max():.2f}m"

        # 4. 灵敏度合理（20~100 mV/Pa）
        results["灵敏度合理"] = bool(
            np.all(data.sensitivities >= 20.0) and
            np.all(data.sensitivities <= 100.0)
        )
        results["灵敏度范围"] = (
            f"{data.sensitivities.min():.2f} ~ "
            f"{data.sensitivities.max():.2f} mV/Pa"
        )

        # 5. 采样率
        results["采样率"] = f"{data.fs} Hz"

        # 6. 声压峰值
        peak_pa = np.max(np.abs(data.pressure_signals))
        results["声压峰值"] = f"{peak_pa:.4e} Pa"

        return results