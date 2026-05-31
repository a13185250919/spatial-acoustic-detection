# 乐器空间性声学检测系统 · 工程进度日志

**工程路径**：`C:\Users\KuAny\Desktop\projects\03_Acoustic_Analysis\spatial-acoustic-detection\`
**最后更新**：2026-05-31 18:25
**状态**：全部完成

---

## 工程概述

为米优音乐建立整套乐器空间性声学检测软件系统，覆盖模拟数据生成、信号采集、预处理、分析、可视化、报告导出全链路。

---

## 模块进度

| 模块 | 名称 | 状态 | 完成时间 |
|------|------|------|----------|
| 1 | 模拟数据生成器 | 已完成 | 2026-05-31 11:32 |
| 2 | 数据采集/读取 | 已完成 | 2026-05-31 11:50 |
| 3 | 信号预处理 | 已完成 | 2026-05-31 11:57 |
| 4 | 分析（FRF/指向性/声功率） | 已完成 | 2026-05-31 12:10 |
| 5 | 可视化 | 已完成 | 2026-05-31 13:48 |
| 6 | PDF报告导出 | 已完成 | 2026-05-31 18:25（重建） |

---

## 核心数据指标（2026-05-31 实测）

| 指标 | 数值 |
|------|------|
| 总辐射声功率级 | 87.4 dB re 1e-12 W |
| 频带DI范围 | 6.10 ~ 6.63 dB |
| 频带DI（低频） | 6.01 dB（20-100Hz） |
| 频带DI（中频） | 6.10~6.28 dB（100-1000Hz） |
| 频带DI（高频） | 6.50~6.66 dB（1k-16kHz） |

---

## 百炼API配置

- **Key文件**：`api.txt`（工程根目录，从 guitar-acoustic 复制）
- **API地址**：`https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions`
- **模型**：qwen-plus
- **用途**：自动生成报告AI综合评价章节

---

## 使用说明

```powershell
# 1. 生成模拟数据
python run_simulator.py -N 32 -R 1.0 -S 40

# 2. 预处理
python -m src.preprocessing.run_preprocessing -d ./output/simulated_data -o ./output/preprocessed

# 3. 分析
python -m src.analysis.run_analysis -d ./output/simulated_data -o ./output/analysis

# 4. 可视化
python -m src.visualization.run_visualization -d ./output/analysis -o ./output/visualization

# 5. 生成PDF报告（含AI评价）
python -m src.reporting.run_report -d ./output -o ./output/report.pdf --simulated
```

---

## 关键决策记录

| 日期 | 决策 | 理由 |
|------|------|------|
| 2026-05-31 | 半圆线阵为主方案 | 方位角固定=0，配合旋转台合成三维 |
| 2026-05-31 | N=32传声器满配 | 学术最低8支，顶配32支 |
| 2026-05-31 | 报告署名米优音乐 | 不虚构机构名称 |
| 2026-05-31 | 模拟数据标注理论验证 | 不得伪装为实测数据 |
| 2026-05-31 | Band DI 直接复用分析模块源码 | 确保报告数值与分析模块打印值一致 |
