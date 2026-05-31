"""
模块4·分析 · 入口脚本

用法：
    python -m src.analysis.run_analysis -d ./output/simulated_data -o ./output/analysis
    python -m src.analysis.run_analysis -d ./output/preprocessed -p ./output/preprocessed/preprocessed_signals.wav -o ./output/analysis

支持两种输入模式：
1. 4文件目录（模拟数据）→ 自动加载 force_signal.wav + multichannel_recording.wav
2. 单文件（预处里后数据）+ 力信号文件 → 手动指定
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import soundfile as sf
from src.acquisition.multichannel_reader import MultichannelReader
from src.preprocessing.signal_preprocessor import Preprocessor, PreprocessingConfig
from src.analysis.frf import FRFAnalyzer
from src.analysis.directivity import DirectivityExtractor
from src.analysis.metrics import DirectivityMetrics, SoundPowerEstimator


def parse_args():
    parser = argparse.ArgumentParser(
        description="乐器空间性声学检测 · 分析模块",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('-d', '--data_dir', type=str, required=True,
                        help='原始数据目录（含标准4文件，或只有预处理WAV时用-p指定）')
    parser.add_argument('-o', '--output_dir', type=str, required=True,
                        help='分析结果输出目录')
    parser.add_argument('-p', '--pressure_file', type=str, default=None,
                        help='声压信号WAV路径（可省略，自动从-d加载）')
    parser.add_argument('-f', '--force_file', type=str, default=None,
                        help='力信号WAV路径（可省略，自动从-d加载）')
    parser.add_argument('--nfft', type=int, default=4096,
                        help='FFT点数，默认4096')
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("  乐器空间性声学检测 · 分析模块")
    print("=" * 60)
    print(f"  数据目录  : {args.data_dir}")
    print(f"  输出目录  : {args.output_dir}")
    print("=" * 60)

    # ---- 步骤1：加载数据 ----
    print("\n[1/5] 加载数据 ...")
    reader = MultichannelReader(fs=48000)

    if args.pressure_file:
        # 手动指定声压文件
        pressure_raw, fs = reader.load_from_wav(
            args.pressure_file,
            force_path=args.force_file
        )
        if args.force_file:
            force, _ = sf.read(args.force_file)
        else:
            force = pressure_raw[:1]
    else:
        data = reader.load_from_directory(args.data_dir)
        force = data.force_signal
        pressure_raw = data.pressure_signals

    print(f"      加载完成：力信号 {force.shape}，声压信号 {pressure_raw.shape}")

    # ---- 步骤2：预处理 ----
    print("\n[2/5] 预处理 ...")
    cfg = PreprocessingConfig(fs=48000, calibrate=False)
    sensitivities = np.ones(pressure_raw.shape[1]) * 50.0
    proc = Preprocessor(cfg, sensitivities)
    pressure = proc.process(pressure_raw, force, apply_windowing=True)
    print(f"      预处理完成：声压 {pressure.shape}")

    # 读取坐标（如果可用）
    if not args.pressure_file:
        mic_pos = data.mic_positions
    else:
        n_ch = pressure.shape[1]
        mic_pos = np.zeros((n_ch, 3))
        mic_pos[:, 0] = 1.0

    # ---- 步骤3：计算FRF ----
    print("\n[3/5] 计算频响函数 ...")
    analyzer = FRFAnalyzer(fs=48000, n_fft=args.nfft)
    frf_matrix, freq_vector = analyzer.compute_frf_matrix(force, pressure)
    print(f"      FRF矩阵：{frf_matrix.shape}，频率分辨率：{freq_vector[1]-freq_vector[0]:.2f}Hz")

    # ---- 步骤4：计算指向性 ----
    print("\n[4/5] 计算指向性参数 ...")
    extractor = DirectivityExtractor(mic_pos, fs=48000)

    # 默认分析频带
    default_bands = [
        (20, 100), (100, 500), (200, 400),
        (500, 1000), (1000, 2000), (2000, 4000),
        (4000, 8000), (8000, 16000)
    ]
    directivity = extractor.extract_bands(frf_matrix, freq_vector, default_bands)

    # 逐频率DI
    di_per_freq = DirectivityMetrics.compute_per_frequency(
        frf_matrix, freq_vector
    )

    # 总声功率
    power_estimator = SoundPowerEstimator(mic_pos)
    p_rms_per_ch = np.sqrt(np.mean(pressure ** 2, axis=0))
    _, Lw_overall = power_estimator.estimate_power(p_rms_per_ch)

    print(f"      指向性指数谱计算完成")
    print(f"      总辐射声功率级：{Lw_overall:.1f} dB re 1e-12 W")
    print(f"\n      各频带指向性指数：")
    for band_name, levels in sorted(directivity.items()):
        di = DirectivityMetrics.directivity_index(np.abs(levels))
        print(f"        {band_name:>16s}  DI = {di:.2f} dB")

    # ---- 步骤5：保存结果 ----
    print("\n[5/5] 保存分析结果 ...")
    np.savez(
        os.path.join(args.output_dir, "analysis_results.npz"),
        frf_matrix=frf_matrix,
        freq_vector=freq_vector,
        di_per_freq=di_per_freq,
        mic_positions=mic_pos,
    )

    # 打印汇总
    print("\n" + "=" * 60)
    print("  分析完成")
    print("=" * 60)
    print(f"\n  频带DI汇总：")
    for band_name, levels in sorted(directivity.items()):
        di = DirectivityMetrics.directivity_index(np.abs(levels))
        print(f"    {band_name:>16s}  DI = {di:.2f} dB")
    print(f"\n  总声功率级: {Lw_overall:.1f} dB re 1e-12 W")
    print("=" * 60)


if __name__ == "__main__":
    main()