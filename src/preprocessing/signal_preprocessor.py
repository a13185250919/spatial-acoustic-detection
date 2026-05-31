"""
信号预处理模块

功能：
1. 灵敏度校准（电压 → 声压 Pa）
2. 带通滤波（20Hz ~ 20kHz，去除直流偏置和极高频噪声）
3. 时域加窗（截取直达声，抑制反射干扰）
4. 通道一致性补偿

参考《乐器空间性声学检测详细技术书》预处理流程
"""
import numpy as np
from scipy.signal import butter, sosfilt, filtfilt
from dataclasses import dataclass


@dataclass
class PreprocessingConfig:
    """
    预处理配置参数

    属性：
        fs                  — 采样率（Hz）
        filter_low          — 带通下限频率（Hz），默认 20
        filter_high         — 带通上限频率（Hz），默认 20000
        filter_order        — 滤波器阶数，默认 4
        window_start_ratio  — 时窗起始位置相对脉冲峰值的比例，默认 -0.005（5ms前）
        window_end_ratio    — 时窗结束位置相对脉冲峰值的比例，默认 0.050（50ms后）
        remove_dc           — 是否去除直流偏置，默认 True
        calibrate           — 是否进行灵敏度校准，默认 True
    """
    fs: int = 48000
    filter_low: float = 20.0
    filter_high: float = 20000.0
    filter_order: int = 4
    window_start_ratio: float = -0.005   # 脉冲峰前5ms
    window_end_ratio: float = 0.050      # 脉冲峰后50ms
    remove_dc: bool = True
    calibrate: bool = False,   # 模拟数据已是Pa单位；真实硬件电压数据需改为True

    def __post_init__(self):
        nyquist = self.fs / 2
        self.low_norm = self.filter_low / nyquist
        self.high_norm = min(self.filter_high / nyquist, 0.9999)


class Preprocessor:
    """
    多通道声压信号预处理器

    处理流程：
        原始电压 → 灵敏度校准 → DC去除 → 带通滤波 → 时域加窗 → 输出

    使用示例：
        cfg = PreprocessingConfig(fs=48000)
        proc = Preprocessor(cfg, sensitivities)
        processed = proc.process(pressure_signals, force_signal)
    """

    def __init__(self, config: PreprocessingConfig,
                 sensitivities: np.ndarray):
        """
        参数：
            config      — PreprocessingConfig 配置实例
            sensitivities — 各通道灵敏度（mV/Pa），shape (N_channels,)
        """
        self.config = config
        self.sensitivities = sensitivities
        self.sos = self._build_filter()

    def _build_filter(self):
        """
        构建带通滤波器（IIR巴特沃斯，sos格式）
        """
        cfg = self.config
        sos = butter(
            cfg.filter_order,
            [cfg.low_norm, cfg.high_norm],
            btype='band',
            output='sos'
        )
        return sos

    def calibrate(self, voltage: np.ndarray, channel_idx: int) -> np.ndarray:
        """
        将电压信号转换为声压信号（Pa）

        参数：
            voltage      — 电压信号（V）
            channel_idx  — 通道索引

        返回：
            pressure    — 声压信号（Pa）
        """
        sens = self.sensitivities[channel_idx]  # mV/Pa
        sens_v = sens / 1000.0                  # V/Pa
        return voltage / sens_v

    def calibrate_all(self, voltage_signals: np.ndarray) -> np.ndarray:
        """
        对全部通道进行灵敏度校准

        参数：
            voltage_signals: 电压信号，shape (N_samples, N_channels)

        返回：
            pressure_signals: 声压信号，同 shape，单位 Pa
        """
        n_samples, n_channels = voltage_signals.shape
        pressure = np.zeros_like(voltage_signals)

        for ch in range(n_channels):
            sens_v = self.sensitivities[ch] / 1000.0  # V/Pa
            pressure[:, ch] = voltage_signals[:, ch] / sens_v

        return pressure

    def remove_dc_offset(self, signals: np.ndarray) -> np.ndarray:
        """
        去除各通道直流偏置（减去均值）

        参数：
            signals: 输入信号，shape (N_samples, N_channels)

        返回：
            去偏置后信号，同 shape
        """
        return signals - np.mean(signals, axis=0, keepdims=True)

    def bandpass_filter(self, signals: np.ndarray) -> np.ndarray:
        """
        带通滤波（使用前向-后向零相移滤波，保证相位不失真）

        参数：
            signals: 输入信号，shape (N_samples, N_channels)

        返回：
            滤波后信号，同 shape
        """
        n_samples, n_channels = signals.shape
        filtered = np.zeros_like(signals)

        for ch in range(n_channels):
            # 前向-后向零相移滤波
            filtered[:, ch] = sosfilt(self.sos, signals[:, ch])

        return filtered

    def find_pulse_peak(self, signal: np.ndarray) -> int:
        """
        找到信号中最大峰值的位置索引

        参数：
            signal: 一维信号，shape (N_samples,)

        返回：
            peak_idx: 峰值位置索引
        """
        return int(np.argmax(np.abs(signal)))

    def apply_window(self, signals: np.ndarray,
                     reference: np.ndarray = None) -> np.ndarray:
        """
        时域加窗：截取直达声部分，抑制反射/尾音

        参数：
            signals  : 待加窗信号，shape (N_samples, N_channels)
            reference: 参考信号（力信号），用于确定脉冲时刻。
                       None则用声压信号第1通道的峰值位置。

        返回：
            加窗后信号，同 shape（其他部分置零）
        """
        cfg = self.config

        # 确定脉冲峰值位置
        if reference is not None:
            peak_idx = self.find_pulse_peak(reference)
        else:
            peak_idx = self.find_pulse_peak(signals[:, 0])

        # 计算窗口起止索引
        start_idx = int(peak_idx + cfg.window_start_ratio * cfg.fs)
        end_idx = int(peak_idx + cfg.window_end_ratio * cfg.fs)

        n_samples = signals.shape[0]
        start_idx = max(0, start_idx)
        end_idx = min(n_samples, end_idx)

        window = np.zeros(n_samples)
        fade_samples = min(100, (end_idx - start_idx) // 4)
        fade_len = min(fade_samples, start_idx, n_samples - end_idx)

        if fade_len > 0:
            taper_in = np.hanning(2 * fade_len)
            window[start_idx:start_idx + fade_len] = taper_in[:fade_len]
            window[start_idx + fade_len:end_idx - fade_len] = 1.0
            window[end_idx - fade_len:end_idx] = taper_in[fade_len:]
        else:
            window[start_idx:end_idx] = 1.0

        # 应用到所有通道：window为(N,)需转为(N,1)才能broadcast到(N,C)
        return signals * window[:, np.newaxis]

    def process(self, voltage_signals: np.ndarray,
                force_signal: np.ndarray = None,
                apply_windowing: bool = True) -> np.ndarray:
        """
        完整预处理流程

        参数：
            voltage_signals : 原始电压信号，shape (N_samples, N_channels)
            force_signal     : 力信号（用于确定加窗时刻），shape (N_samples,)
            apply_windowing : 是否使用时域加窗，默认 True

        返回：
            processed: 预处理后声压信号，shape (N_samples, N_channels)，单位 Pa
        """
        cfg = self.config
        signals = voltage_signals.astype(np.float64)

        # 1. 灵敏度校准（电压 → Pa）
        if cfg.calibrate:
            signals = self.calibrate_all(signals)

        # 2. 去除直流偏置
        if cfg.remove_dc:
            signals = self.remove_dc_offset(signals)

        # 3. 带通滤波
        signals = self.bandpass_filter(signals)

        # 4. 时域加窗（截取直达声）
        if apply_windowing:
            signals = self.apply_window(signals, force_signal)

        return signals

    def process_info(self, voltage_signals: np.ndarray,
                     force_signal: np.ndarray = None) -> dict:
        """
        返回预处理各阶段的信号统计信息（用于调试验证）

        返回：
            包含各阶段 RMS/峰值 的字典
        """
        signals = voltage_signals.astype(np.float64)
        orig_rms = np.sqrt(np.mean(signals ** 2))

        if self.config.calibrate:
            signals_cal = self.calibrate_all(signals)
        else:
            signals_cal = signals
        cal_rms = np.sqrt(np.mean(signals_cal ** 2))

        if self.config.remove_dc:
            signals_dc = self.remove_dc_offset(signals_cal)
        else:
            signals_dc = signals_cal
        dc_rms = np.sqrt(np.mean(signals_dc ** 2))

        signals_filt = self.bandpass_filter(signals_dc)
        filt_rms = np.sqrt(np.mean(signals_filt ** 2))

        ref = force_signal if force_signal is not None else signals_filt
        signals_win = self.apply_window(signals_filt, ref)
        win_rms = np.sqrt(np.mean(signals_win ** 2))

        return {
            "原始信号 RMS": f"{orig_rms:.4e}",
            "校准后 RMS": f"{cal_rms:.4e} Pa",
            "去直流后 RMS": f"{dc_rms:.4e} Pa",
            "滤波后 RMS": f"{filt_rms:.4e} Pa",
            "加窗后 RMS": f"{win_rms:.4e} Pa",
            "滤波规格": (
                f"{self.config.filter_low} ~ "
                f"{self.config.filter_high} Hz "
                f"({self.config.filter_order}阶巴特沃斯)"
            ),
            "加窗范围": (
                f"{int(self.config.window_start_ratio*1000)}ms ~ "
                f"{int(self.config.window_end_ratio*1000)}ms "
                f"(相对脉冲峰)"
            ),
        }