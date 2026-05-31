"""
模块5·可视化 · 入口脚本

用法：
    python -m src.visualization.run_visualization -d ./output/analysis -o ./output/visualization

前置条件：
    analysis_results.npz（FRF矩阵+频率轴+DI谱+坐标）
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
from src.visualization.directivity_plots import DirectivityPlotter
from src.visualization.spectrum_plots import SpectrumPlotter


def parse_args():
    parser = argparse.ArgumentParser(
        description="乐器空间性声学检测 · 可视化模块",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('-d', '--data_dir', type=str,
                        default='./output/analysis',
                        help='分析结果目录（含analysis_results.npz）')
    parser.add_argument('-o', '--output_dir', type=str,
                        default='./output/visualization',
                        help='可视化图片输出目录')
    parser.add_argument('--style', type=str, default='paper',
                        choices=['paper', 'color'],
                        help='绘图风格：paper=黑白适合出版，color=彩色')
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("  乐器空间性声学检测 · 可视化模块")
    print("=" * 60)
    print(f"  数据目录  : {args.data_dir}")
    print(f"  输出目录  : {args.output_dir}")
    print("=" * 60)

    # ---- 步骤1：加载分析结果 ----
    print("\n[1/3] 加载分析结果 ...")
    npz_path = os.path.join(args.data_dir, "analysis_results.npz")
    if not os.path.exists(npz_path):
        print(f"  [FAIL] 未找到 {npz_path}")
        print("  请先运行模块4分析：python -m src.analysis.run_analysis ...")
        return

    data = np.load(npz_path, allow_pickle=True)
    frf_matrix = data['frf_matrix']
    freq_vector = data['freq_vector']
    di_per_freq = data['di_per_freq']
    mic_positions = data['mic_positions']
    print(f"      加载完成：FRF {frf_matrix.shape}，频率 {freq_vector[1]:.2f}Hz分辨率")

    # ---- 步骤2：指向性可视化 ----
    print("\n[2/3] 生成指向性图表 ...")

    from src.analysis.directivity import DirectivityExtractor
    from src.analysis.metrics import DirectivityMetrics, SoundPowerEstimator

    dplotter = DirectivityPlotter(mic_positions, args.output_dir, style=args.style)

    # 提取各频带指向性
    extractor = DirectivityExtractor(mic_positions)
    default_bands = [
        (100, 500), (500, 1000), (1000, 2000),
        (2000, 4000), (4000, 8000)
    ]
    directivity = extractor.extract_bands(frf_matrix, freq_vector, default_bands)

    # 极坐标指向性图（多频带）
    dplotter.plot_polar_bands(directivity,
                               filename="directivity_polar.png")

    # 3D球面指向性（主测试频带 1k-2k）
    if '1000-2000Hz' in directivity:
        sphere_data = extractor.full_directivity_sphere(
            frf_matrix, freq_vector, 1000, 2000
        )
        dplotter.plot_3d_sphere(sphere_data, '1000-2000Hz',
                                  filename="directivity_3d_1kHz.png")

    # 方位角切片（赤道平面）
    slice_data = extractor.extract_azimuthal_slice(
        frf_matrix, freq_vector, 1000, 2000
    )
    dplotter.plot_azimuth_slice(slice_data, '1000-2000Hz',
                                  filename="azimuth_slice_1kHz.png")

    # DI谱
    dplotter.plot_di_spectrum(freq_vector, di_per_freq,
                                filename="di_spectrum.png")

    # ---- 步骤3：频谱可视化 ----
    print("\n[3/3] 生成频谱图表 ...")

    splotter = SpectrumPlotter(args.output_dir, style=args.style)

    # 声功率谱
    power_estimator = SoundPowerEstimator(mic_positions)
    Lw_spectrum = power_estimator.estimate_spectrum(frf_matrix, freq_vector)
    _, Lw_overall = power_estimator.estimate_power(
        np.sqrt(np.mean(
            np.load(os.path.join(args.data_dir.replace('analysis', 'preprocessed'),
                               'preprocessed_signals.wav'), allow_pickle=True
        )**2, axis=0)) if False else
        np.sqrt(np.mean(np.abs(frf_matrix[:100]), axis=0))  # 简化估算
    )
    splotter.plot_power_spectrum(freq_vector, Lw_spectrum,
                                  filename="power_spectrum.png")

    # FRF平均谱
    splotter.plot_frf_average(freq_vector, frf_matrix,
                               filename="frf_average.png")

    # DI汇总柱状图
    band_di = {}
    for band_name, levels in directivity.items():
        band_di[band_name] = DirectivityMetrics.directivity_index(np.abs(levels))

    # 重新估算总功率
    p_rms = np.sqrt(np.mean(np.abs(frf_matrix[:100]), axis=0))
    _, Lw_overall = power_estimator.estimate_power(p_rms)

    splotter.plot_band_summary(band_di, Lw_overall,
                                 filename="band_summary.png")

    print("\n" + "=" * 60)
    print("  可视化完成")
    print("=" * 60)
    print(f"\n  输出目录：{args.output_dir}")
    print(f"  图片列表：")
    for fname in sorted(os.listdir(args.output_dir)):
        if fname.endswith('.png'):
            fsize = os.path.getsize(os.path.join(args.output_dir, fname))
            print(f"    {fname:40s}  {fsize//1024} KB")
    print("=" * 60)


if __name__ == "__main__":
    main()