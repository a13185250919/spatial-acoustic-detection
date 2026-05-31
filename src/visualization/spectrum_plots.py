"""
频谱可视化模块

功能：
1. 声功率谱图
2. 多通道FRF平均谱图
3. 相干函数图
4. 指向性指数谱图

依赖：matplotlib>=3.7.0, numpy
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class SpectrumPlotter:
    """频谱可视化工具"""

    def __init__(self, output_dir: str, style: str = 'paper'):
        """
        参数：
            output_dir — 图片输出目录
            style      — 绘图风格，默认 'paper'（黑白）
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        if style == 'paper':
            plt.rcParams.update({
                'font.family': 'serif',
                'font.size': 10,
                'axes.labelsize': 10,
                'axes.titlesize': 11,
                'legend.fontsize': 9,
                'xtick.labelsize': 9,
                'ytick.labelsize': 9,
                'figure.dpi': 150,
                'savefig.dpi': 150,
                'savefig.bbox': 'tight',
            })

    def plot_power_spectrum(self, freq_vector: np.ndarray,
                            Lw_spectrum: np.ndarray,
                            filename: str = "power_spectrum.png",
                            figsize: tuple = (10, 4)):
        """
        声功率级谱图

        参数：
            freq_vector  — 频率轴（Hz）
            Lw_spectrum — 声功率级谱（dB ref 1e-12 W），shape (N_freq,)
            filename    — 输出文件名
            figsize     — 图形尺寸
        """
        fig, ax = plt.subplots(figsize=figsize)

        valid = freq_vector > 0
        ax.semilogx(freq_vector[valid], Lw_spectrum[valid],
                    color='darkred', linewidth=1.2)
        ax.fill_between(freq_vector[valid], 0, Lw_spectrum[valid],
                        alpha=0.15, color='darkred')

        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('Sound Power Level (dB re 1e-12 W)')
        ax.set_title('Radiated Sound Power Spectrum')
        ax.set_xlim(20, 20000)
        ax.grid(True, alpha=0.4, which='both')

        plt.tight_layout()
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path)
        plt.close()
        print(f"      [OK] {filename}")
        return path

    def plot_frf_average(self, freq_vector: np.ndarray,
                         frf_matrix: np.ndarray,
                         filename: str = "frf_average.png",
                         figsize: tuple = (10, 5)):
        """
        多通道FRF平均幅值谱图

        参数：
            freq_vector — 频率轴（Hz）
            frf_matrix  — FRF矩阵，shape (N_freq, N_channels)
            filename    — 输出文件名
            figsize     — 图形尺寸
        """
        magnitude = np.mean(np.abs(frf_matrix), axis=1)
        magnitude_db = 20 * np.log10(magnitude + 1e-12)

        fig, ax = plt.subplots(figsize=figsize)

        valid = freq_vector > 0
        ax.semilogx(freq_vector[valid], magnitude_db[valid],
                    color='darkgreen', linewidth=1.2)

        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('Mean FRF Magnitude (dB ref 1)')
        ax.set_title('Multi-channel FRF Average Spectrum')
        ax.set_xlim(20, 20000)
        ax.grid(True, alpha=0.4, which='both')

        plt.tight_layout()
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path)
        plt.close()
        print(f"      [OK] {filename}")
        return path

    def plot_coherence(self, freq_vector: np.ndarray,
                       coherence: np.ndarray,
                       filename: str = "coherence.png",
                       figsize: tuple = (10, 3)):
        """
        相干函数图

        参数：
            freq_vector — 频率轴（Hz）
            coherence  — 相干函数（0~1），shape (N_freq,)
            filename   — 输出文件名
            figsize    — 图形尺寸
        """
        fig, ax = plt.subplots(figsize=figsize)

        valid = freq_vector > 0
        ax.semilogx(freq_vector[valid], coherence[valid],
                    color='purple', linewidth=1.0, alpha=0.8)

        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('Coherence (0~1)')
        ax.set_title('Coherence Function')
        ax.set_xlim(20, 20000)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.4, which='both')

        plt.tight_layout()
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path)
        plt.close()
        print(f"      [OK] {filename}")
        return path

    def plot_band_summary(self, band_di: dict,
                          Lw_overall: float,
                          filename: str = "band_summary.png",
                          figsize: tuple = (10, 4)):
        """
        各频带DI汇总柱状图

        参数：
            band_di     — {频带名: DI值(dB)}
            Lw_overall — 总声功率级（标注在标题）
            filename   — 输出文件名
            figsize    — 图形尺寸
        """
        band_names = sorted(band_di.keys())
        di_values = [band_di[k] for k in band_names]

        fig, ax = plt.subplots(figsize=figsize)
        bars = ax.bar(range(len(band_names)), di_values,
                      color='steelblue', alpha=0.8)

        ax.set_xticks(range(len(band_names)))
        ax.set_xticklabels(band_names, rotation=30, ha='right')
        ax.set_ylabel('Directivity Index (dB)')
        ax.set_title(f'Band-wise Directivity Index  |  Overall Lw = {Lw_overall:.1f} dB')
        ax.grid(True, alpha=0.4, axis='y')

        # 数值标签
        for bar, val in zip(bars, di_values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.1,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=8)

        plt.tight_layout()
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path)
        plt.close()
        print(f"      [OK] {filename}")
        return path