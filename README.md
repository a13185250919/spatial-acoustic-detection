# 乐器空间性声学检测系统

**所属机构**：米优音乐
**版本**：v0.1（开发中）
**编制日期**：2026-05-31

---

## 系统简介

本系统为米优音乐研发的乐器空间性声学检测软件，实现从模拟数据生成、多通道信号采集、预处理、分析、可视化到报告导出的完整测量流水线。

## 技术基础

- **理论依据**：传声器阵列灵活配置技术手册（LAB-MIC-CONFIG-001 v1.1）
- **硬件参考**：标准MVP硬件搭建技术书 / 实验室硬件搭建技术书
- **模拟依据**：模拟原始测量数据生成技术指导书

## 模块架构

| 模块 | 路径 | 职责 |
|------|------|------|
| 配置层 | `config/` | 阵列参数、模拟器参数 |
| 模块1·模拟器 | `src/simulator/` | 生成模拟测量数据（力锤+多通道声压） |
| 模块2·采集 | `src/acquisition/` | 读取真实硬件 WAV 数据 |
| 模块3·预处理 | `src/preprocessing/` | 校准、滤波、加窗 |
| 模块4·分析 | `src/analysis/` | FRF计算、指向性提取、声功率估算 |
| 模块5·可视化 | `src/visualization/` | 极坐标图、3D球图、频谱图 |
| 模块6·报告 | `src/reporting/` | PDF报告导出 |

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 生成模拟数据（默认32传声器满配）

```bash
python run_simulator.py --num_mics 32 --radius 1.0
```

### 分析模拟数据

```bash
python run_analysis.py --data_dir ./output/simulated_data
```

## 传声器数量配置

支持 N = 8 ~ 32，参考技术手册配置：

| N | 仰角间隔 | 适用场景 |
|:---:|:---:|------|
| 8 | 25.71° | 学术最低配置 |
| 12 | 16.36° | 推荐入门 |
| 16 | 12.00° | MVP标准 |
| 24 | 7.83° | 高分辨率 |
| 32 | 5.81° | 顶配半圆线阵 |

## 输出文件说明

```
output/
├── force_signal.wav          # 力锤激励信号
├── multichannel_recording.wav # 多通道声压信号
├── mic_positions.csv         # 传声器三维坐标
└── calibration.csv          # 各通道灵敏度校准值
```

## 技术栈

- Python 3.10+
- NumPy / SciPy — 信号处理
- soundfile — 多通道音频读写
- matplotlib — 可视化
- reportlab — PDF报告生成