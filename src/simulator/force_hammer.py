"""
力锤冲击信号建模

生成半正弦力锤激励脉冲，参考《模拟原始测量数据生成技术指导书》

脉冲模型：
    x(t) = A·sin(πt/τ),  0 ≤ t ≤ τ
    x(t) = 0,             其他
"""
import numpy as np
import soundfile as sf


class ForceHammerSignal:
    """力锤冲击信号生成器"""

    def __init__(self, fs: int = 48000):
        """
        参数：
            fs: 采样率（Hz），默认 48000
        """
        self.fs = fs

    def generate_pulse(self, amplitude: float = 10.0,
                       pulse_width: float = 0.0002,
                       t0: float = 0.05,
                       duration: float = 1.0) -> np.ndarray:
        """
        生成半正弦力锤脉冲

        参数：
            amplitude: 峰值力（N），默认 10.0 N
            pulse_width: 脉冲宽度（s），默认 0.2 ms
            t0: 冲击时刻（s），默认 0.05 s
            duration: 信号总时长（s），默认 1.0 s

        返回：
            force: shape (N_samples,)，力信号（单位：N）
        """
        n_samples = int(duration * self.fs)
        force = np.zeros(n_samples)

        idx_start = int(t0 * self.fs)
        pulse_len = max(1, int(pulse_width * self.fs))
        idx_end = idx_start + pulse_len

        if idx_end > n_samples:
            idx_end = n_samples
            pulse_len = idx_end - idx_start

        t_pulse = np.linspace(0, pulse_width, pulse_len, endpoint=False)
        half_sine = amplitude * np.sin(np.pi * t_pulse / pulse_width)
        force[idx_start:idx_end] = half_sine

        return force

    def save_wav(self, force: np.ndarray, filepath: str,
                 subtype: str = 'FLOAT'):
        """
        保存力信号为 WAV 文件

        参数：
            force: 力信号数组（单位：N）
            filepath: 保存路径
            subtype: 音频子格式，默认 'FLOAT'
                     推荐 'FLOAT' 用于分析（无量化误差）
        """
        sf.write(filepath, force.astype(np.float32), self.fs,
                 subtype=subtype)

    def verify_pulse(self, force: np.ndarray) -> dict:
        """
        验证力信号脉冲特性

        参数：
            force: 力信号数组

        返回：
            包含脉冲参数的字典
        """
        peak_idx = np.argmax(np.abs(force))
        peak_val = force[peak_idx]
        peak_time = peak_idx / self.fs

        # 能量
        rms = np.sqrt(np.mean(force ** 2))

        return {
            "峰值时刻 (s)": f"{peak_time:.4f}",
            "峰值力 (N)": f"{peak_val:.4f}",
            "有效值 RMS (N)": f"{rms:.4f}",
            "采样率 (Hz)": self.fs,
            "总采样点数": len(force),
        }