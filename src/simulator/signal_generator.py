"""
多通道信号合成模块

功能：
1. 将力锤信号与各通道脉冲响应卷积（频域高效实现）
2. 叠加高斯白噪声
3. 输出 multichannel_recording.wav

参考《模拟原始测量数据生成技术指导书》
"""
import numpy as np
import soundfile as sf
from config.array_config import ArrayConfig
from src.simulator.mic_array import build_mic_positions, elevation_angles_from_coords
from src.simulator.force_hammer import ForceHammerSignal
from src.simulator.radiation_model import RadiationModel


class SignalGenerator:
    """多通道声压信号生成器"""

    def __init__(self, config: ArrayConfig, fs: int = 48000,
                 seed: int = 42):
        """
        参数：
            config: 传声器阵列配置
            fs: 采样率（Hz）
            seed: 随机种子（保证可复现）
        """
        self.config = config
        self.fs = fs
        self.rng = np.random.default_rng(seed)
        self.duration = 1.0  # 信号时长（s）

        # 构建坐标和角度
        self.coords = build_mic_positions(config)
        self.distances = np.linalg.norm(self.coords, axis=1)
        self.theta_deg = elevation_angles_from_coords(self.coords)

        # 初始化子模块
        self.hammer = ForceHammerSignal(fs=fs)
        self.radiation = RadiationModel(fs=fs)

        # 构建源频谱
        b_src, a_src = self.radiation.build_source_spectrum()
        self.b_src = b_src
        self.a_src = a_src

    def generate_impulse(self, duration: float = None) -> np.ndarray:
        """
        生成源频谱的脉冲响应（最小相位）

        参数：
            duration: 时长（s），默认 self.duration

        返回：
            impulse: shape (N_samples,)
        """
        if duration is None:
            duration = self.duration
        n = int(duration * self.fs)
        impulse = np.zeros(n)
        impulse[0] = 1.0
        return self.radiation.apply_radiation()

    def synthesize_channel(self, force: np.ndarray,
                          channel_idx: int) -> np.ndarray:
        """
        合成单个通道的声压信号

        流程：
        1. 计算该通道的频率响应 H_i(f)
        2. 与力信号频谱相乘（频域卷积）
        3. 逆FFT得到时域信号

        参数：
            force: 力锤信号，shape (N_samples,)
            channel_idx: 通道索引

        返回：
            signal: shape (N_samples,)，单位 Pa
        """
        n_samples = len(force)
        freq = np.fft.rfftfreq(n_samples, d=1.0 / self.fs)

        # 源频谱 S(f)
        S_f = np.fft.rfft(force, n=n_samples)

        # 该通道的距离和角度
        dist = self.distances[channel_idx]
        theta = self.theta_deg[channel_idx]

        # 单极子+偶极子指向性
        alpha = self.radiation.alpha_max * np.minimum(
            freq / self.radiation.f_directivity, 1.0
        )
        alpha = np.maximum(alpha, 0.0)
        D = 1.0 + alpha * np.cos(np.radians(theta))

        # 距离衰减
        atten = 1.0 / dist

        # 相位延迟
        c = 343.0
        tau = dist / c
        phase = -2j * np.pi * freq * tau
        delay = np.exp(phase)

        # H_i(f) = S(f) × (1/r) × D × exp(-j2πfτ)
        H_f = S_f * atten * D * delay

        # 逆FFT → 时域信号
        signal = np.fft.irfft(H_f, n=n_samples)

        return signal

    def synthesize_all_channels(self, force: np.ndarray) -> np.ndarray:
        """
        合成全部通道的声压信号

        参数：
            force: 力锤信号，shape (N_samples,)

        返回：
            signals: shape (N_samples, N_channels)，单位 Pa
        """
        n_samples = len(force)
        n_channels = self.config.num_mics
        signals = np.zeros((n_samples, n_channels), dtype=np.float64)

        for ch in range(n_channels):
            signals[:, ch] = self.synthesize_channel(force, ch)

        return signals

    def add_noise(self, signals: np.ndarray,
                 snr_db: float = 40.0) -> np.ndarray:
        """
        叠加高斯白噪声

        参数：
            signals: 纯净声压信号，shape (N_samples, N_channels)
            snr_db: 目标信噪比（dB），默认 40 dB

        返回：
            noisy: 加噪后信号，同 shape
        """
        rms_clean = np.sqrt(np.mean(signals ** 2, axis=0))
        avg_rms = np.mean(rms_clean)
        noise_std = avg_rms / (10 ** (snr_db / 20.0))

        noise = self.rng.standard_normal(signals.shape) * noise_std
        return signals + noise

    def generate(self, snr_db: float = 40.0,
                 save_dir: str = None):
        """
        生成完整模拟数据

        参数：
            snr_db: 信噪比（dB）
            save_dir: 保存目录，None 则不保存

        返回：
            (force, signals): 力信号 + 多通道声压信号
        """
        # 1. 生成力锤信号
        force = self.hammer.generate_pulse(
            amplitude=10.0,
            pulse_width=0.0002,
            t0=0.05,
            duration=self.duration
        )

        # 2. 合成全部通道
        signals = self.synthesize_all_channels(force)

        # 3. 叠加噪声
        signals_noisy = self.add_noise(signals, snr_db=snr_db)

        # 4. 保存
        if save_dir is not None:
            import os
            os.makedirs(save_dir, exist_ok=True)

            self.hammer.save_wav(
                force,
                os.path.join(save_dir, "force_signal.wav")
            )

            sf.write(
                os.path.join(save_dir, "multichannel_recording.wav"),
                signals_noisy.astype(np.float32),
                self.fs,
                subtype='FLOAT'
            )

        return force, signals_noisy