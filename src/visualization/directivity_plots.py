"""
指向性可视化模块

功能：
1. 极坐标指向性图（各频带）
2. 3D球面指向性图
3. 方位角切片图
4. 指向性指数谱图

依赖：matplotlib>=3.7.0, numpy
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize


class DirectivityPlotter:
    """
    指向性可视化工具

    支持：
    - 多频带极坐标指向性图
    - 3D球面指向性热力图
    - 指向性指数谱
    """

    def __init__(self, mic_positions: np.ndarray,
                 output_dir: str,
                 style: str = 'paper'):
        """
        参数：
            mic_positions — 传声器坐标，shape (N_channels, 3)，单位 m
            output_dir   — 图片输出目录
            style        — 绘图风格，默认 'paper'（黑白，适合出版）
        """
        self.mic_positions = mic_positions
        self.output_dir = output_dir
        self.n_channels = mic_positions.shape[0]

        # 计算方位角和仰角
        self.radii = np.linalg.norm(mic_positions, axis=1)
        self.azimuth_deg = np.degrees(np.arctan2(mic_positions[:, 1], mic_positions[:, 0]))
        cos_el = mic_positions[:, 2] / (self.radii + 1e-12)
        cos_el = np.clip(cos_el, -1.0, 1.0)
        self.elevation_deg = np.degrees(np.arccos(cos_el))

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

    def _get_azimuth_order(self):
        """返回方位角排序索引（逆时针从0°开始）"""
        order = np.argsort(self.azimuth_deg)
        az_sorted = self.azimuth_deg[order]
        return order, az_sorted

    def plot_polar_bands(self, directivity_db: dict,
                         ref_level: float = None,
                         filename: str = "directivity_polar.png",
                         figsize: tuple = (12, 8)):
        """
        多频带指向性极坐标图（2D极坐标polar plot）

        参数：
            directivity_db — {频带名: levels_db}，levels_db shape (N_channels,)
            ref_level      — 参考级（dB），默认以最大值为0dB
            filename       — 输出文件名
            figsize        — 图形尺寸（英寸）
        """
        n_bands = len(directivity_db)
        cols = min(3, n_bands)
        rows = (n_bands + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols,
                                  subplot_kw={'projection': 'polar'},
                                  figsize=(figsize[0], figsize[1] * rows / 3))
        if n_bands == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        order, az_sorted = self._get_azimuth_order()

        for ax, (band_name, levels) in zip(axes, directivity_db.items()):
            # 插值到360点，绘制平滑曲线
            levels_ordered = levels[order]
            az_rad = np.radians(az_sorted)

            # 插值扩展到2π闭合
            num_pts = max(len(az_sorted), 8)
            f_interp = lambda x: np.interp(x, az_rad, levels_ordered,
                                             left=levels_ordered[-1], right=levels_ordered[0])
            theta = np.linspace(0, 2 * np.pi, 360)
            r_interp = f_interp(theta)

            # 参考级
            if ref_level is None:
                r_max = np.max(r_interp)
                r_plot = r_interp - r_max
            else:
                r_plot = r_interp - ref_level

            # 颜色映射
            colors = cm.plasma(np.linspace(0.1, 0.9, 360))
            for i in range(359):
                ax.plot([theta[i], theta[i + 1]],
                        [r_plot[i], r_plot[i + 1]],
                        color='steelblue', linewidth=1.5, alpha=0.9)

            # 填充
            ax.fill(theta, r_plot, color='steelblue', alpha=0.15)

            ax.set_theta_zero_location('N')
            ax.set_theta_direction(-1)
            ax.set_title(f"{band_name}", pad=10)
            ax.set_rlabel_position(45)
            # 径向网格
            ax.grid(True, alpha=0.4)

        # 隐藏多余的子图
        for ax in axes[n_bands:]:
            ax.set_visible(False)

        plt.tight_layout()
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path)
        plt.close()
        print(f"      [OK] {filename}")
        return path

    def plot_3d_sphere(self, sphere_data: dict,
                        f_band: str,
                        filename: str = "directivity_3d_sphere.png",
                        figsize: tuple = (8, 7)):
        """
        3D球面指向性热力图

        参数：
            sphere_data — DirectivityExtractor.full_directivity_sphere() 输出
            f_band     — 频带名称（标题用）
            filename   — 输出文件名
            figsize    — 图形尺寸
        """
        az = np.radians(sphere_data['azimuth'])
        el = np.radians(sphere_data['elevation'])
        levels = sphere_data['levels_db']

        # 归一化到0~1
        levels_norm = (levels - levels.min()) / (levels.max() - levels.min() + 1e-12)

        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d', computed_zorder=False)

        # 散点图
        scatter = ax.scatter(
            az, el, levels,
            c=levels, cmap='plasma',
            s=60, alpha=0.85, zorder=10
        )

        # 颜色条
        cbar = fig.colorbar(scatter, ax=ax, shrink=0.6, pad=0.1)
        cbar.set_label('Level (dB)', fontsize=9)

        ax.set_xlabel('Azimuth (rad)')
        ax.set_ylabel('Elevation (rad)')
        ax.set_zlabel('Level (dB)')
        ax.set_title(f'3D Directivity: {f_band}', pad=15)

        plt.tight_layout()
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path)
        plt.close()
        print(f"      [OK] {filename}")
        return path

    def plot_di_spectrum(self, freq_vector: np.ndarray,
                         di_per_freq: np.ndarray,
                         filename: str = "di_spectrum.png",
                         figsize: tuple = (10, 4)):
        """
        指向性指数谱图

        参数：
            freq_vector — 频率轴（Hz）
            di_per_freq — 逐频率DI(dB)，shape (N_freq,)
            filename    — 输出文件名
            figsize     — 图形尺寸
        """
        fig, ax = plt.subplots(figsize=figsize)

        valid = freq_vector > 0
        ax.plot(freq_vector[valid], di_per_freq[valid],
                color='steelblue', linewidth=1.2)
        ax.fill_between(freq_vector[valid], 0, di_per_freq[valid],
                        alpha=0.2, color='steelblue')

        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('Directivity Index (dB)')
        ax.set_title('Directivity Index Spectrum')
        ax.set_xscale('log')
        ax.grid(True, alpha=0.4, which='both')
        ax.set_xlim(20, 20000)

        plt.tight_layout()
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path)
        plt.close()
        print(f"      [OK] {filename}")
        return path

    def plot_azimuth_slice(self, slice_data: dict,
                           f_band: str,
                           filename: str = "azimuth_slice.png",
                           figsize: tuple = (8, 4)):
        """
        方位角切片指向性曲线

        参数：
            slice_data — DirectivityExtractor.extract_azimuthal_slice() 输出
            f_band    — 频带名称（标题用）
            filename  — 输出文件名
            figsize   — 图形尺寸
        """
        if not slice_data:
            print(f"      [SKIP] {filename} (no equatorial data)")
            return None

        az_deg = np.array(list(slice_data.keys()), dtype=float)
        levels = np.array(list(slice_data.values()))

        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(az_deg, levels, 'o-', color='steelblue',
                linewidth=1.5, markersize=4)

        ax.set_xlabel('Azimuth (deg)')
        ax.set_ylabel('Relative Level (dB)')
        ax.set_title(f'Azimuthal Slice: {f_band}')
        ax.set_xlim(-180, 180)
        ax.grid(True, alpha=0.4)

        plt.tight_layout()
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path)
        plt.close()
        print(f"      [OK] {filename}")
        return path