# 乐器空间性声学检测系统 · 开发日志

**工程路径**：`C:\Users\KuAny\Desktop\projects\03_Acoustic_Analysis\spatial-acoustic-detection\`

---

## 2026-05-31

### 18:20 — 模块6·PDF报告重建 完成（重写）

**背景**：上级反馈原PDF报告不符合需求，删除后重建。

**重建内容**：
```
src/reporting/
  __init__.py
  report_builder.py   ← 专业PDF报告生成器
  run_report.py       ← 入口脚本
```

**修复的关键Bug**：
- Band DI 计算错误：直接从 NPZ 读取 di_per_freq（逐频率点DI，均值0.25dB），
  而非调用分析模块的 extract_bands（频带平均FRF后算DI，6+ dB）。
  最终改为直接复用分析模块源码（DirectivityExtractor + FRFAnalyzer），
  确保报告数值与分析模块打印值一致。
- Lw 估算错误：FRF矩阵各通道差异极小，FRF-based Lw 偏低。
  改用与原分析模块一致的时域 RMS 压力法，得出 87.4 dB。
- API Key 路径错误：api.txt 复制到 spatial-acoustic-detection/ 根目录。

**百炼 API**：
- 从 guitar-acoustic/api.txt 加载 DashScope API Key
- 百炼 URL: `https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions`
- 模型: qwen-plus
- AI 评价章节：基于检测数据自动生成，包含数据概览、指向性特征、声功率特征、综合评价与建议

**报告结构（5章+AI评价）**：
1. 检测条件概述（硬件配置/阵列参数/关键指标速览）
2. 指向性分析结果（极坐标图/3D球面/DI谱/各频带DI数据表）
3. 声功率分析结果（功率谱/各频带功率对比表）
4. AI综合评价（百炼API生成，约1300字）
5. 结论（关键发现/数据局限性说明）

**测试验证**（`python -m src.reporting.run_report -d ./output -o ./output/report.pdf --simulated`）：
- [OK] 总声功率级：87.4 dB re 1e-12 W
- [OK] 频带DI范围：6.10 ~ 6.63 dB
- [OK] AI评价生成成功（1298字）
- [OK] PDF生成：622.8 KB

---

### 17:27 — 模块1~5 全链路测试

（已通过，详见 11:32 条目）
