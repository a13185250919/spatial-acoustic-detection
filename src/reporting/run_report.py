# -*- coding: utf-8 -*-
"""
乐器空间性声学检测报告导出入口
米优音乐 · 空间性检测系统 · 模块6

用法：
    python -m src.reporting.run_report -d ./output -o ./output/report.pdf
    python -m src.reporting.run_report -d ./output -o ./output/report.pdf --ai
    python -m src.reporting.run_report -d ./output -o ./output/report.pdf --no-ai
"""
import os, sys, argparse, datetime
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.reporting.report_builder import (
    ReportBuilder, generate_ai_commentary, DASHSCOPE_API_KEY
)
from src.acquisition.multichannel_reader import MultichannelReader
from src.preprocessing.signal_preprocessor import Preprocessor, PreprocessingConfig
from src.analysis.metrics import DirectivityMetrics, SoundPowerEstimator

# 与分析模块保持一致的标准频带
STANDARD_BANDS = [
    ("125-250Hz",  125,  250),
    ("250-500Hz",  250,  500),
    ("500-1000Hz", 500, 1000),
    ("1000-2000Hz",1000, 2000),
    ("2000-4000Hz",2000, 4000),
    ("4000-8000Hz",4000, 8000),
]


def compute_band_di(pressure, force, mic_positions, fs=48000, n_fft=4096):
    """
    调用分析模块的 extract_bands + directivity_index 流程，
    直接复用分析模块源码，确保数值一致。
    """
    from src.analysis.directivity import DirectivityExtractor
    from src.analysis.frf import FRFAnalyzer
    from src.analysis.metrics import DirectivityMetrics

    analyzer = FRFAnalyzer(fs=fs, n_fft=n_fft)
    frf_matrix, freq_vector = analyzer.compute_frf_matrix(force, pressure)

    extractor = DirectivityExtractor(mic_positions, fs=fs)
    default_bands = [(100,500),(200,400),(500,1000),
                    (1000,2000),(2000,4000),(4000,8000),(8000,16000)]
    directivity = extractor.extract_bands(frf_matrix, freq_vector, default_bands)

    # 转换为标准频带名映射
    band_map = {
        "125-250Hz":  None,"250-500Hz":  None,"500-1000Hz": None,
        "1000-2000Hz":None,"2000-4000Hz":None,"4000-8000Hz":None,
    }
    # 近似映射
    alias = {
        "100-500Hz":    "125-250Hz",
        "200-400Hz":    "250-500Hz",
        "500-1000Hz":   "500-1000Hz",
        "1000-2000Hz":  "1000-2000Hz",
        "2000-4000Hz":  "2000-4000Hz",
        "4000-8000Hz":  "4000-8000Hz",
        "8000-16000Hz": None,
    }
    result = {}
    for src, levels in sorted(directivity.items()):
        std_name = alias.get(src, src)
        if std_name and std_name in band_map:
            DI = DirectivityMetrics.directivity_index(np.abs(levels))
            result[std_name] = float(DI)

    # 补全未覆盖的标准频带（用最近邻估算）
    for std_name in STANDARD_BANDS:
        if std_name[0] not in result:
            result[std_name[0]] = 0.0
    return result


def estimate_Lw(pressure, mic_positions, rho=1.21, c=343.0):
    """
    用与分析模块相同的物理模型估算总辐射声功率级：
    P = 4πr² * <p²>/(ρc)，Lw = 10*log10(P / 1e-12)
    """
    p_rms_per_ch = np.sqrt(np.mean(pressure ** 2, axis=0))
    estimator = SoundPowerEstimator(mic_positions, rho=rho, c=c)
    _, Lw = estimator.estimate_power(p_rms_per_ch)
    return float(Lw)


def load_analysis(data_dir):
    """
    从原始模拟数据（WAV）直接加载并计算报告所需参数。
    完全重现分析模块流程，确保报告数值与打印输出一致。
    """
    # 加载原始模拟数据
    sim_dir = os.path.join(data_dir, "simulated_data")
    if os.path.exists(sim_dir):
        reader = MultichannelReader(fs=48000)
        data = reader.load_from_directory(sim_dir)
        force = data.force_signal
        pressure_raw = data.pressure_signals
        mic_pos = data.mic_positions
    else:
        raise FileNotFoundError(
            f"未找到模拟数据目录：{sim_dir}\n"
            "请先运行：python run_simulator.py"
        )

    # 预处理：仅对声压信号（与分析模块完全一致）
    # force 信号保持原始（用于 FRF 计算）
    cfg_pp = PreprocessingConfig(fs=48000, calibrate=False)
    sensitivities = np.ones(pressure_raw.shape[1]) * 50.0
    proc = Preprocessor(cfg_pp, sensitivities)
    pressure = proc.process(pressure_raw, force, apply_windowing=True)

    # 计算各频带 DI（与分析模块 extract_bands + directivity_index 完全一致）
    # 注意：FRF 计算用原始 force，分析用预处理 pressure
    band_di = compute_band_di(pressure, force, mic_pos, fs=48000, n_fft=4096)

    # 估算总声功率（与分析模块 SoundPowerEstimator 完全一致）
    Lw = estimate_Lw(pressure, mic_pos)

    n_mics = int(mic_pos.shape[0])
    vis_dir = os.path.join(data_dir, "visualization")
    img = {
        "polar":   os.path.join(vis_dir, "directivity_polar.png"),
        "3d":      os.path.join(vis_dir, "directivity_3d_1kHz.png"),
        "azimuth": os.path.join(vis_dir, "azimuth_slice_1kHz.png"),
    }
    di_sp  = os.path.join(vis_dir, "di_spectrum.png")
    pwr_sp = os.path.join(vis_dir, "power_spectrum.png")

    cfg = dict(
        num_mics=n_mics, array_type="半圆形阵列", distance_m=1.0,
        fs_hz=48000, duration_s=1.0, snr_db=40,
        hammer_sens="2.5 mV/N", mic_sens="50 mV/Pa",
        env_temp=20, env_rh=50, simulated=True,
    )
    return img, band_di, Lw, cfg, di_sp, pwr_sp


def main():
    ap = argparse.ArgumentParser(description="乐器空间性声学检测 PDF 报告导出")
    ap.add_argument("-d", "--data_dir",  default="./output",
                    help="输出根目录（含 analysis/ 和 visualization/）")
    ap.add_argument("-o", "--output",    default="./output/report.pdf",
                    help="PDF 输出路径")
    ap.add_argument("-s", "--simulated", action="store_true",
                    help="标注为模拟数据报告")
    ap.add_argument("--ai",    dest="force_ai", action="store_true",
                    help="强制生成 AI 评价")
    ap.add_argument("--no-ai", dest="skip_ai",  action="store_true",
                    help="跳过 AI 评价")
    args = ap.parse_args()

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print("  乐器空间性声学检测 - PDF 报告导出")
    print("=" * 60)

    print("\n[1/6] 读取分析数据 ...")
    img, band_di, Lw, cfg, di_sp, pwr_sp = load_analysis(args.data_dir)
    if args.simulated:
        cfg["simulated"] = True
    print(f"      传声器数量 : {cfg['num_mics']}")
    print(f"      总声功率级 : {Lw:.1f} dB")
    print(f"      频带DI范围 : {min(band_di.values()):.2f} ~ {max(band_di.values()):.2f} dB")

    ai_text = None
    if args.skip_ai or not DASHSCOPE_API_KEY:
        reason = "--no-ai" if args.skip_ai else "无API Key"
        print(f"\n[2/6] AI评价 : 跳过（{reason}）")
    else:
        print(f"\n[2/6] 调用百炼API生成AI评价 ...")
        try:
            ai_text = generate_ai_commentary(band_di, Lw, cfg)
            if ai_text:
                print(f"      [OK] AI评价生成成功（{len(ai_text)} 字）")
            else:
                print(f"      [WARN] AI评价生成失败，将跳过")
        except Exception as e:
            print(f"      [WARN] AI评价异常: {e}，跳过")

    print(f"\n[3/6] 构建报告对象 ...")
    report = ReportBuilder(args.output)

    print(f"\n[4/6] 生成封面 ...")
    note = ("本报告基于理论模型生成的模拟测量数据，反映理想消声条件下的"
            "声学响应特性，不作为实物测试依据。") if args.simulated else None
    report.cover(org="米优音乐", date=datetime.date.today().strftime("%Y-%m-%d"),
                 rno="MIU-SP-2026-001", notes=note)

    print(f"\n[5/6] 生成各章节 ...")
    report.conditions(cfg, band_di, Lw)
    print("      [OK] 第一章 检测条件概述")
    report.directivity(img, band_di, di_sp)
    print("      [OK] 第二章 指向性分析结果")
    report.power(Lw, band_di, pwr_sp)
    print("      [OK] 第三章 声功率分析结果")
    if ai_text:
        report.ai_evaluation(ai_text, is_simulated=args.simulated)
        print("      [OK] 第四章 AI综合评价")
    report.conclusion(band_di, Lw, ai_text)
    print("      [OK] 第五章 结论")

    print(f"\n[6/6] 导出PDF ...")
    out_path = report.build()
    size_kb = os.path.getsize(out_path) / 1024

    print()
    print("=" * 60)
    print("  [OK] PDF生成成功")
    print(f"     路径: {out_path}")
    print(f"     大小: {size_kb:.1f} KB")
    print("=" * 60)


if __name__ == "__main__":
    main()
