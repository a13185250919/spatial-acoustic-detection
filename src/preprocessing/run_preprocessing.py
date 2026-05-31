"""
模块3·信号预处理 · 入口脚本

用法：
    python -m src.preprocessing.run_preprocessing -d ./output/simulated_data -o ./output/preprocessed
    python -m src.preprocessing.run_preprocessing -d ./output/simulated_data -o ./output/preprocessed --show_info
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
from src.acquisition.multichannel_reader import MultichannelReader
from src.preprocessing.signal_preprocessor import Preprocessor, PreprocessingConfig


def parse_args():
    parser = argparse.ArgumentParser(
        description="乐器空间性声学检测 · 信号预处理模块",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('-d', '--data_dir', type=str, required=True,
                        help='数据目录（包含标准4文件）')
    parser.add_argument('-o', '--output_dir', type=str, required=True,
                        help='预处理输出目录')
    parser.add_argument('--show_info', action='store_true',
                        help='打印各处理阶段统计信息')
    parser.add_argument('--no_window', action='store_true',
                        help='关闭时域加窗步骤')
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("  乐器空间性声学检测 · 信号预处理模块")
    print("=" * 60)
    print(f"  数据目录  : {args.data_dir}")
    print(f"  输出目录  : {args.output_dir}")
    print("=" * 60)

    # ---- 步骤1：加载原始数据 ----
    print("\n[1/4] 加载原始数据 ...")
    reader = MultichannelReader(fs=48000)
    data = reader.load_from_directory(args.data_dir)
    print(f"      加载完成：{data.n_channels}通道，{data.fs}Hz，{data.duration:.2f}s")

    # ---- 步骤2：打印原始数据统计 ----
    print("\n[2/4] 原始数据统计 ...")
    orig_peak = np.max(np.abs(data.pressure_signals))
    orig_rms = np.sqrt(np.mean(data.pressure_signals ** 2))
    print(f"      声压峰值: {orig_peak:.4e} Pa")
    print(f"      声压RMS : {orig_rms:.4e} Pa")

    # ---- 步骤3：预处理 ----
    print("\n[3/4] 执行预处理 ...")
    cfg = PreprocessingConfig(
        fs=data.fs,
        filter_low=20.0,
        filter_high=20000.0,
        filter_order=4,
        window_start_ratio=-0.005,
        window_end_ratio=0.050,
        remove_dc=True,
        calibrate=True,
    )

    proc = Preprocessor(cfg, data.sensitivities)

    # 打印各阶段统计（可选）
    if args.show_info:
        info = proc.process_info(
            data.pressure_signals,
            data.force_signal
        )
        print("\n      各处理阶段信号统计:")
        for k, v in info.items():
            print(f"        {k}: {v}")

    # 注意：模拟数据 multichannel_recording.wav 已是 Pa 单位，
    # calibrate 默认为 False；真实硬件数据才需要 True
    processed = proc.process(
        data.pressure_signals,
        data.force_signal,
        apply_windowing=not args.no_window
    )

    proc_peak = np.max(np.abs(processed))
    proc_rms = np.sqrt(np.mean(processed ** 2))
    nonzero = np.count_nonzero(processed)
    print(f"\n      预处理后声压峰值: {proc_peak:.4e} Pa")
    print(f"      预处理后声压RMS : {proc_rms:.4e} Pa")
    print(f"      非零样本比例: {nonzero}/{processed.size} "
          f"({100*nonzero/processed.size:.1f}%)")

    # ---- 步骤4：保存预处理结果 ----
    print("\n[4/4] 保存预处理结果 ...")
    # 存储为 FLOAT32，与原始格式一致
    import soundfile as sf

    preprocessed_wav = os.path.join(args.output_dir, "preprocessed_signals.wav")
    sf.write(preprocessed_wav, processed.astype(np.float32),
             data.fs, subtype='FLOAT')

    # 保存配置说明
    config_txt = os.path.join(args.output_dir, "preprocessing_config.txt")
    with open(config_txt, "w", encoding="utf-8") as f:
        f.write(f"预处理配置参数\n")
        f.write(f"================\n")
        f.write(f"采样率: {cfg.fs} Hz\n")
        f.write(f"带通滤波: {cfg.filter_low} ~ {cfg.filter_high} Hz\n")
        f.write(f"滤波器阶数: {cfg.filter_order}\n")
        f.write(f"加窗范围: {cfg.window_start_ratio*1000:.0f}ms ~ "
                f"{cfg.window_end_ratio*1000:.0f}ms (相对脉冲峰)\n")
        f.write(f"灵敏度校准: {cfg.calibrate}\n")
        f.write(f"直流去除: {cfg.remove_dc}\n")
        f.write(f"输入数据: {data.source_info}\n")

    print(f"      保存: {preprocessed_wav}")
    print(f"      保存: {config_txt}")

    # ---- 打印文件列表 ----
    print("\n" + "=" * 60)
    print("  预处理完成")
    print("=" * 60)
    for fname in sorted(os.listdir(args.output_dir)):
        fpath = os.path.join(args.output_dir, fname)
        size = os.path.getsize(fpath)
        print(f"    {fname:<40} ({size:,} bytes)")
    print("=" * 60)


if __name__ == "__main__":
    main()