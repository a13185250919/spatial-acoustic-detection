"""
模块1·模拟数据生成器 · 入口脚本

用法：
    python run_simulator.py --num_mics 16 --radius 1.0 [--snr 40]
    python run_simulator.py --num_mics 8 --radius 0.5 --output ./output
    python run_simulator.py  # 使用默认参数：16支，1.0m半径，40dB SNR
"""
import argparse
import os
import sys

# 将工程根目录加入路径
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from config.array_config import ArrayConfig, ArrayType
from src.simulator.mic_array import build_mic_positions, save_positions_csv
from src.simulator.signal_generator import SignalGenerator
from src.simulator.force_hammer import ForceHammerSignal
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="乐器空间性声学检测 · 模拟数据生成器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
传声器数量（N）可配置范围：8~32

参考标准（来自《传声器阵列灵活配置技术手册》）：
  N=8   → 仰角间隔 25.71°，学术最低配置
  N=12  → 仰角间隔 16.36°，推荐入门
  N=16  → 仰角间隔 12.00°，MVP标准配置
  N=24  → 仰角间隔  7.83°，高分辨率
  N=32  → 仰角间隔  5.81°，顶配半圆线阵

示例：
  python run_simulator.py --num_mics 16 --radius 1.0 --snr 40
  python run_simulator.py -N 12 -R 0.5 -S 35
        """
    )
    parser.add_argument('-N', '--num_mics', type=int, default=32,
                        help='传声器数量（8~32），默认 16')
    parser.add_argument('-R', '--radius', type=float, default=1.0,
                        help='阵列半径（米），默认 1.0')
    parser.add_argument('-S', '--snr', type=float, default=40.0,
                        help='信噪比（dB），默认 40.0')
    parser.add_argument('-O', '--output', type=str, default=None,
                        help='输出目录路径，默认 ./output')
    parser.add_argument('--array_type', type=str, default='semi_circle',
                        choices=['semi_circle', 'sphere_spiral'],
                        help='阵列形式，默认 semi_circle')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子，默认 42（保证可复现）')

    return parser.parse_args()


def main():
    args = parse_args()

    # 输出目录
    output_dir = args.output
    if output_dir is None:
        output_dir = os.path.join(ROOT, "output", "simulated_data")
    os.makedirs(output_dir, exist_ok=True)

    # ========== 步骤1：阵列配置 ==========
    array_type = (ArrayType.SEMI_CIRCLE
                  if args.array_type == 'semi_circle'
                  else ArrayType.SPHERE_SPIRAL)

    config = ArrayConfig(
        num_mics=args.num_mics,
        radius=args.radius,
        array_type=array_type,
    )

    print("=" * 60)
    print("  乐器空间性声学检测 · 模拟数据生成器")
    print("=" * 60)
    print(f"  传声器数量 : {config.num_mics}")
    print(f"  阵列半径   : {config.radius} m")
    print(f"  阵列形式   : {config.array_type.value}")
    print(f"  信噪比     : {args.snr} dB")
    print(f"  随机种子   : {args.seed}")
    print(f"  输出目录   : {output_dir}")
    print("=" * 60)

    # ========== 步骤2：生成传声器坐标 ==========
    print("\n[1/3] 生成传声器坐标 ...")
    coords = build_mic_positions(config)
    pos_file = os.path.join(output_dir, "mic_positions.csv")
    save_positions_csv(coords, pos_file)
    print(f"      保存至: {pos_file}")

    # ========== 步骤3：生成校准文件 ==========
    print("\n[2/3] 生成校准文件 ...")
    nominal_sensitivity = 50.0  # mV/Pa
    rng = np.random.default_rng(args.seed)
    sensitivities = nominal_sensitivity * (
        1 + 0.02 * rng.uniform(-1, 1, config.num_mics)
    )
    cal_lines = ["Channel,Sensitivity_mV_per_Pa"]
    for i, sens in enumerate(sensitivities, 1):
        cal_lines.append(f"{i},{sens:.4f}")
    cal_file = os.path.join(output_dir, "calibration.csv")
    with open(cal_file, "w", encoding="utf-8") as f:
        f.write("\n".join(cal_lines))
    print(f"      保存至: {cal_file}")

    # ========== 步骤4：生成力锤 + 多通道声压信号 ==========
    print("\n[3/3] 合成多通道声压信号 ...")
    from config.array_config import ArrayConfig as AC2
    gen = SignalGenerator(config, fs=48000, seed=args.seed)
    force, signals = gen.generate(snr_db=args.snr, save_dir=output_dir)

    # 验证力锤信号
    hammer_sig = ForceHammerSignal(fs=48000)
    info = hammer_sig.verify_pulse(force)
    print(f"\n      力锤脉冲验证:")
    for k, v in info.items():
        print(f"        {k}: {v}")

    # ========== 完成 ==========
    print("\n" + "=" * 60)
    print("  生成完成！")
    print("=" * 60)
    print(f"\n  输出文件列表:")
    for fname in sorted(os.listdir(output_dir)):
        fpath = os.path.join(output_dir, fname)
        size = os.path.getsize(fpath)
        print(f"    {fname:<40} ({size:,} bytes)")

    print(f"\n  总测量位置数: {config.num_mics} 传声器 × 1 角度 = {config.num_mics}")
    print("  提示: 若需多角度旋转数据，需在旋转台模块中进一步处理")
    print("=" * 60)


if __name__ == "__main__":
    main()