"""
模块2·数据采集/读取 · 入口脚本

用法：
    python -m src.acquisition.run_acquisition --data_dir ./output/simulated_data
    python -m src.acquisition.run_acquisition -d ./output/simulated_data --verify

该脚本用于：
1. 加载标准4文件目录的测量数据
2. 验证数据完整性
3. 打印数据摘要
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.acquisition.multichannel_reader import MultichannelReader
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="乐器空间性声学检测 · 数据采集/读取模块",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
    python -m src.acquisition.run_acquisition -d ./output/simulated_data
    python -m src.acquisition.run_acquisition -d ./output/simulated_data --verify
        """
    )
    parser.add_argument('-d', '--data_dir', type=str, required=True,
                        help='数据目录路径（包含标准4个文件）')
    parser.add_argument('--verify', action='store_true',
                        help='执行数据完整性验证')
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  乐器空间性声学检测 · 数据采集/读取模块")
    print("=" * 60)
    print(f"  数据目录: {args.data_dir}")
    print("=" * 60)

    # 加载数据
    reader = MultichannelReader(fs=48000)
    data = reader.load_from_directory(args.data_dir)

    # 打印摘要
    print(f"\n【数据摘要】")
    print(f"  数据来源 : {data.source_info}")
    print(f"  采样率   : {data.fs} Hz")
    print(f"  采样点数 : {data.n_samples} ({data.duration:.2f}s)")
    print(f"  传声器数 : {data.n_channels}")

    # 坐标信息
    radii = np.linalg.norm(data.mic_positions, axis=1)
    print(f"\n【坐标信息】")
    print(f"  半径范围 : {radii.min():.3f} ~ {radii.max():.3f} m")
    print(f"  X范围    : {data.mic_positions[:,0].min():.3f} ~ {data.mic_positions[:,0].max():.3f} m")
    print(f"  Z范围    : {data.mic_positions[:,2].min():.3f} ~ {data.mic_positions[:,2].max():.3f} m")

    # 校准信息
    print(f"\n【校准信息】")
    print(f"  灵敏度   : {data.sensitivities.min():.2f} ~ "
          f"{data.sensitivities.max():.2f} mV/Pa")

    # 信号信息
    force_peak = np.max(np.abs(data.force_signal))
    pressure_peak = np.max(np.abs(data.pressure_signals))
    pressure_rms = np.sqrt(np.mean(data.pressure_signals ** 2))

    print(f"\n【信号信息】")
    print(f"  力信号峰值 : {force_peak:.4f}")
    print(f"  声压峰值   : {pressure_peak:.4e} Pa")
    print(f"  声压RMS    : {pressure_rms:.4e} Pa")
    print(f"  信道能量分布（前8通道RMS）:")
    for ch in range(min(8, data.n_channels)):
        ch_rms = np.sqrt(np.mean(data.pressure_signals[:, ch] ** 2))
        print(f"    Ch{ch+1:2d}: {ch_rms:.4e} Pa")

    # 验证（可选）
    if args.verify:
        print(f"\n【数据完整性验证】")
        results = reader.verify_data(data)
        for k, v in results.items():
            ok = "[OK]" if (isinstance(v, bool) and v) else ("[OK]" if v else "[FAIL]")
            print(f"  {ok} {k}: {v}")

    print("\n" + "=" * 60)
    print("  读取完成")
    print("=" * 60)


if __name__ == "__main__":
    main()