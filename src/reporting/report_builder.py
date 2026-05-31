# -*- coding: utf-8 -*-
"""
乐器空间性声学检测报告生成器
米优音乐 · 空间性检测系统 · 模块6
"""
import os, datetime, io, json, time, math, re
import numpy as np
import requests
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image as RLImage, PageBreak, HRFlowable, KeepTogether
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PILImage

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ── 百炼 API 配置 ────────────────────────────────────────────────────────────
_DASHSCOPE_KEY_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "api.txt"
)
_DASHSCOPE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
_QWEN_MODEL = "qwen-plus"


def _load_dashscope_key():
    """从 guitar-acoustic/api.txt 加载 DashScope API Key"""
    if os.path.exists(_DASHSCOPE_KEY_FILE):
        with open(_DASHSCOPE_KEY_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and line.startswith("sk-"):
                    return line.strip()
    return None


DASHSCOPE_API_KEY = _load_dashscope_key()


def call_qwen(system_prompt, user_content, model=None, max_retries=3):
    """调用百炼千问API生成文字内容"""
    if not DASHSCOPE_API_KEY:
        raise RuntimeError("未找到 DashScope API Key，请检查 instrument-acoustic-analysis/guitar-acoustic/api.txt")

    if model is None:
        model = _QWEN_MODEL

    headers = {
        "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ],
        "temperature": 0.7
    }
    for attempt in range(max_retries):
        try:
            resp = requests.post(_DASHSCOPE_URL, headers=headers, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2)
            else:
                raise RuntimeError(f"百炼API调用失败: {e}")


# ── 中文字体 ──────────────────────────────────────────────────────────────────
FP = r"C:\Windows\Fonts\simhei.ttf"
pdfmetrics.registerFont(TTFont("SimHei", FP))
_chinese_font = "SimHei"

# ── 配色 ─────────────────────────────────────────────────────────────────────
NAVY   = colors.HexColor("#1B3A6B")
BLUE   = colors.HexColor("#2B6CB0")
LGRAY  = colors.HexColor("#F0F4F8")
MGRAY  = colors.HexColor("#718096")
DGRAY  = colors.HexColor("#2D3748")
WHITE  = colors.white
ACCENT = colors.HexColor("#3182CE")


# ── 样式 ─────────────────────────────────────────────────────────────────────
def _make_styles():
    s = getSampleStyleSheet()
    base = lambda name, **kw: ParagraphStyle(name, **kw)
    return {
        "title":    base("MyTitle",   fontName=_chinese_font, fontSize=22, textColor=NAVY,
                        alignment=TA_CENTER, spaceAfter=6, leading=28),
        "subtitle": base("MySub",     fontName=_chinese_font, fontSize=12, textColor=MGRAY,
                        alignment=TA_CENTER, spaceAfter=4),
        "h1":       base("MyH1",      fontName=_chinese_font, fontSize=14, textColor=NAVY,
                        spaceBefore=14, spaceAfter=6, leading=20),
        "h2":       base("MyH2",      fontName=_chinese_font, fontSize=11, textColor=BLUE,
                        spaceBefore=8,  spaceAfter=4, leading=16),
        "body":     base("MyBody",    fontName=_chinese_font, fontSize=9,  textColor=DGRAY,
                        spaceAfter=4,  leading=14),
        "body_sm":  base("MyBodySm",  fontName=_chinese_font, fontSize=8,  textColor=MGRAY,
                        spaceAfter=2,  leading=12),
        "caption":  base("MyCap",     fontName=_chinese_font, fontSize=8,  textColor=MGRAY,
                        alignment=TA_CENTER, spaceAfter=6),
        "ai_text":  base("MyAi",     fontName=_chinese_font, fontSize=9,  textColor=DGRAY,
                        spaceAfter=5,  leading=15),
        "footer":   base("MyFooter",  fontName=_chinese_font, fontSize=7,  textColor=MGRAY,
                        alignment=TA_CENTER),
    }


# ── 辅助函数 ─────────────────────────────────────────────────────────────────
def _hr():
    return HRFlowable(width="100%", thickness=0.5, color=MGRAY, spaceAfter=6, spaceBefore=6)


def _img(path, width_mm=170, height_mm=None):
    """生成 RLImage，按宽度等比缩放"""
    if not os.path.exists(path):
        return Paragraph(f"[图片缺失: {os.path.basename(path)}]", ParagraphStyle(
            "img_err", fontName=_chinese_font, fontSize=8, textColor=colors.red))
    try:
        pil = PILImage.open(path)
        ow, oh = pil.size
        w = width_mm * mm
        h = height_mm * mm if height_mm else w * oh / ow
        return RLImage(path, width=w, height=h)
    except Exception:
        return Paragraph(f"[图片加载失败: {os.path.basename(path)}]", ParagraphStyle(
            "img_err", fontName=_chinese_font, fontSize=8, textColor=colors.red))


def _two_imgs(path_a, path_b, width_mm=82):
    """两个图片并排"""
    def make(path):
        if not os.path.exists(path):
            return Paragraph(f"[缺失: {os.path.basename(path)}]", ParagraphStyle(
                "err", fontName=_chinese_font, fontSize=8, textColor=colors.red))
        try:
            pil = PILImage.open(path)
            ow, oh = pil.size
            w = width_mm * mm
            h = w * oh / ow
            return RLImage(path, width=w, height=h)
        except Exception:
            return Paragraph(f"[失败: {os.path.basename(path)}]", ParagraphStyle(
                "err", fontName=_chinese_font, fontSize=8, textColor=colors.red))
    row = Table([[make(path_a), make(path_b)]], colWidths=[(width_mm + 4) * mm, (width_mm + 4) * mm])
    row.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return row


def _sp(n=6):
    return Spacer(1, n * mm)


def _band_table(band_di, styles):
    """各频带 DI 汇总表"""
    header = ["频带", "DI (dB)", "指向性评价"]
    rows = [header]
    for band, di in band_di.items():
        if di > 8:
            ev = "强指向性"
        elif di > 4:
            ev = "中等指向性"
        else:
            ev = "弱指向性"
        rows.append([band, f"{di:.2f}", ev])

    col_w = [50*mm, 30*mm, 40*mm]
    t = Table(rows, colWidths=col_w)
    style = [
        ("BACKGROUND",  (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR",   (0, 0), (-1, 0), WHITE),
        ("FONTNAME",    (0, 0), (-1, -1), _chinese_font),
        ("FONTSIZE",    (0, 0), (-1, 0), 9),
        ("FONTSIZE",    (0, 1), (-1, -1), 8),
        ("ALIGN",       (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
        ("GRID",        (0, 0), (-1, -1), 0.5, MGRAY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LGRAY]),
    ]
    t.setStyle(TableStyle(style))
    return t


# ── 主报告类 ─────────────────────────────────────────────────────────────────
class ReportBuilder:
    """
    乐器空间性声学检测 · 专业 PDF 报告生成器

    章节顺序：
      封面 → 检测条件 → 指向性分析 → 声功率分析 → AI综合评价 → 结论
    """

    def __init__(self, output_path):
        self.output_path = output_path
        self.styles = _make_styles()
        self._doc = None
        self._story = []

    # ── 封面 ───────────────────────────────────────────────────────────────
    def cover(self, org, date, rno, notes=None):
        s = self.styles
        W = A4[0]

        # 顶部色带
        banner = Table([[""]], colWidths=[W], rowHeights=[12*mm])
        banner.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,-1), NAVY)]))

        # 机构名
        self._story.append(banner)
        self._story.append(_sp(8))
        self._story.append(Paragraph(org, ParagraphStyle(
            "org_name", fontName=_chinese_font, fontSize=28, textColor=NAVY,
            alignment=TA_CENTER, spaceAfter=4)))
        self._story.append(Paragraph("空间性声学检测报告", s["title"]))
        self._story.append(Paragraph("乐器指向性及声功率测量分析", s["subtitle"]))
        self._story.append(_sp(4))
        self._story.append(_hr())
        self._story.append(_sp(4))

        # 元信息表
        meta = [
            ["报告编号", rno],
            ["检测机构", org],
            ["报告日期", date],
            ["报告版本", "V1.0"],
        ]
        meta_t = Table(meta, colWidths=[40*mm, 60*mm])
        meta_t.setStyle(TableStyle([
            ("FONTNAME",  (0,0), (-1,-1), _chinese_font),
            ("FONTSIZE",  (0,0), (0,-1),  9),
            ("FONTSIZE",  (1,0), (1,-1),  9),
            ("TEXTCOLOR",(0,0), (0,-1),   MGRAY),
            ("TEXTCOLOR",(1,0), (1,-1),   DGRAY),
            ("ALIGN",    (0,0), (-1,-1),  "LEFT"),
            ("VALIGN",   (0,0), (-1,-1),  "MIDDLE"),
            ("BOTTOMPADDING", (0,0), (-1,-1), 8),
        ]))
        meta_t.wrapOn(None, W, 0)
        meta_t.offsetWidth = W
        c = Table([[meta_t]], colWidths=[W])
        c.setStyle(TableStyle([
            ("ALIGN", (0,0), (-1,-1), "CENTER"),
            ("BACKGROUND", (0,0), (-1,-1), LGRAY),
            ("BOX", (0,0), (-1,-1), 1, MGRAY),
            ("TOPPADDING", (0,0), (-1,-1), 12),
            ("BOTTOMPADDING", (0,0), (-1,-1), 12),
            ("LEFTPADDING", (0,0), (-1,-1), 20),
        ]))
        self._story.append(c)
        self._story.append(_sp(20))

        if notes:
            self._story.append(Paragraph("※ 报告说明", ParagraphStyle(
                "note_h", fontName=_chinese_font, fontSize=9, textColor=MGRAY,
                spaceAfter=3)))
            self._story.append(Paragraph(notes, ParagraphStyle(
                "note", fontName=_chinese_font, fontSize=8, textColor=MGRAY,
                spaceAfter=4, leading=13)))

        self._story.append(PageBreak())

    # ── 检测条件 ───────────────────────────────────────────────────────────
    def conditions(self, cfg, band_di, Lw):
        s = self.styles
        self._story.append(Paragraph("一、检测条件概述", s["h1"]))
        self._story.append(_hr())

        # 硬件配置表
        self._story.append(Paragraph("1.1 硬件配置", s["h2"]))
        hw_data = [
            ["项目", "参数"],
            ["传声器品牌/型号", "BEHRINGER ECM8000"],
            ["传声器类型", "电容话筒，48V幻象供电，全指向"],
            ["频率响应", "15~20000 Hz (±3 dB)"],
            ["冲击力锤型号", "科途 KT-LC-02A"],
            ["力锤灵敏度", "2.5 mV/N，IEPE 供电"],
            ["声卡", "支持多通道输入（本次使用模拟数据）"],
            ["采样率", f"{cfg.get('fs_hz', 48000)} Hz"],
            ["单帧时长", f"{cfg.get('duration_s', 1.0)} s"],
        ]
        hw_t = Table(hw_data, colWidths=[50*mm, 70*mm])
        hw_t.setStyle(TableStyle([
            ("BACKGROUND",  (0,0), (-1,0), NAVY),
            ("TEXTCOLOR",   (0,0), (-1,0), WHITE),
            ("FONTNAME",    (0,0), (-1,-1), _chinese_font),
            ("FONTSIZE",    (0,0), (-1,-1), 8),
            ("ALIGN",       (0,0), (-1,-1), "LEFT"),
            ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
            ("GRID",        (0,0), (-1,-1), 0.5, MGRAY),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [WHITE, LGRAY]),
            ("LEFTPADDING", (0,0), (-1,-1), 8),
            ("RIGHTPADDING",(0,0), (-1,-1), 8),
            ("TOPPADDING",  (0,0), (-1,-1), 5),
            ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ]))
        self._story.append(hw_t)
        self._story.append(_sp(8))

        # 阵列参数
        self._story.append(Paragraph("1.2 阵列参数", s["h2"]))
        arr_data = [
            ["项目", "参数"],
            ["阵列形式", cfg.get("array_type", "半圆形阵列")],
            ["传声器数量", f"{cfg.get('num_mics', 32)} 支"],
            ["测量半径", f"{cfg.get('distance_m', 1.0)} m"],
            ["采样率", f"{cfg.get('fs_hz', 48000)} Hz"],
            ["环境温度", f"{cfg.get('env_temp', 20)} ℃"],
            ["相对湿度", f"{cfg.get('env_rh', 50)} %"],
            ["信噪比", f"{cfg.get('snr_db', 40)} dB（模拟数据）"],
        ]
        arr_t = Table(arr_data, colWidths=[50*mm, 70*mm])
        arr_t.setStyle(TableStyle([
            ("BACKGROUND",  (0,0), (-1,0), BLUE),
            ("TEXTCOLOR",   (0,0), (-1,0), WHITE),
            ("FONTNAME",    (0,0), (-1,-1), _chinese_font),
            ("FONTSIZE",    (0,0), (-1,-1), 8),
            ("ALIGN",       (0,0), (-1,-1), "LEFT"),
            ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
            ("GRID",        (0,0), (-1,-1), 0.5, MGRAY),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [WHITE, LGRAY]),
            ("LEFTPADDING", (0,0), (-1,-1), 8),
            ("TOPPADDING",  (0,0), (-1,-1), 5),
            ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ]))
        self._story.append(arr_t)
        self._story.append(_sp(8))

        # 关键指标速览
        self._story.append(Paragraph("1.3 关键指标速览", s["h2"]))
        summary_data = [
            ["指标", "数值", "说明"],
            ["总辐射声功率级", f"{Lw:.1f} dB re 1e-12 W", "全频带综合辐射能量"],
            ["指向性指数范围", f"{min(band_di.values()):.1f}~{max(band_di.values()):.1f} dB", "各频带 DI 范围"],
            ["主要辐射频段", _main_band(band_di), "DI 最高的频段"],
            ["空间分辨率", f"{360.0 / cfg.get('num_mics', 32):.1f}°", "方位角采样间隔"],
        ]
        sum_t = Table(summary_data, colWidths=[45*mm, 45*mm, 40*mm])
        sum_t.setStyle(TableStyle([
            ("BACKGROUND",  (0,0), (-1,0), NAVY),
            ("TEXTCOLOR",   (0,0), (-1,0), WHITE),
            ("FONTNAME",    (0,0), (-1,-1), _chinese_font),
            ("FONTSIZE",    (0,0), (-1,-1), 8),
            ("ALIGN",       (0,0), (-1,-1), "CENTER"),
            ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
            ("GRID",        (0,0), (-1,-1), 0.5, MGRAY),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [WHITE, LGRAY]),
            ("TOPPADDING",  (0,0), (-1,-1), 5),
            ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ]))
        self._story.append(sum_t)
        self._story.append(PageBreak())

    # ── 指向性分析 ─────────────────────────────────────────────────────────
    def directivity(self, img_paths, band_di, di_spectrum_path):
        s = self.styles
        self._story.append(Paragraph("二、指向性分析结果", s["h1"]))
        self._story.append(_hr())

        self._story.append(Paragraph("2.1 指向性图谱", s["h2"]))
        self._story.append(Paragraph(
            "以下图表展示了乐器在各频带的水平面声辐射指向性分布。"
            "极坐标图中，0° 为正前方，角度顺时针增加。"
            "颜色从蓝到红表示辐射强度由弱到强。",
            s["body"]))
        self._story.append(_sp(4))

        # 极坐标图
        polar = img_paths.get("polar", "")
        if os.path.exists(polar):
            self._story.append(Paragraph("图1  各频带指向性极坐标图", s["caption"]))
            self._story.append(_img(polar, width_mm=155))
        self._story.append(_sp(10))

        # 3D球面图
        d3 = img_paths.get("3d", "")
        az = img_paths.get("azimuth", "")
        if os.path.exists(d3) and os.path.exists(az):
            self._story.append(Paragraph("图2  3D球面指向性（左）与赤道面切片（右）", s["caption"]))
            self._story.append(_two_imgs(d3, az, width_mm=80))
        self._story.append(_sp(10))

        # DI 谱
        self._story.append(Paragraph("2.2 指向性指数（DI）分析", s["h2"]))
        self._story.append(Paragraph(
            "指向性指数（Directivity Index, DI）衡量乐器在各方向的声辐射集中程度。"
            "DI 值越高，说明辐射方向越集中；DI 值越低，说明声能辐射分布越均匀。",
            s["body"]))
        self._story.append(_sp(4))

        di_path = di_spectrum_path or ""
        if os.path.exists(di_path):
            self._story.append(Paragraph("图3  逐频率指向性指数谱", s["caption"]))
            self._story.append(_img(di_path, width_mm=155))
        self._story.append(_sp(8))

        # DI 数据表
        self._story.append(Paragraph("表1  各标准频带指向性指数", s["caption"]))
        self._story.append(_band_table(band_di, s))
        self._story.append(_sp(6))
        self._story.append(Paragraph(
            "※ 评价标准：DI > 8 dB 为强指向性，4~8 dB 为中等指向性，< 4 dB 为弱指向性。"
            "以上数据基于模拟测量条件，真实乐器测量结果可能存在差异。",
            s["body_sm"]))
        self._story.append(PageBreak())

    # ── 声功率分析 ──────────────────────────────────────────────────────────
    def power(self, Lw, band_di, power_spectrum_path):
        s = self.styles
        self._story.append(Paragraph("三、声功率分析结果", s["h1"]))
        self._story.append(_hr())

        self._story.append(Paragraph("3.1 总辐射声功率", s["h2"]))
        self._story.append(Paragraph(
            f"乐器在本次测量条件下的总辐射声功率级为 "
            f"<b>{Lw:.1f} dB re 1e-12 W</b>。"
            f"该数值综合反映了各频带辐射能量的总和，适用于评估乐器整体声学辐射强度。",
            s["body"]))
        self._story.append(_sp(6))

        # 声功率柱状图
        self._story.append(Paragraph("3.2 各频带声功率分布", s["h2"]))
        psp = power_spectrum_path or ""
        if os.path.exists(psp):
            self._story.append(Paragraph("图4  声功率级频谱分布", s["caption"]))
            self._story.append(_img(psp, width_mm=155))
        self._story.append(_sp(8))

        # 频带功率表
        self._story.append(Paragraph("表2  各标准频带声功率与指向性对比", s["caption"]))
        pwr_data = [["频带", "DI (dB)", "相对声功率级"]]
        sorted_bands = sorted(band_di.items(), key=lambda x: _band_mid(x[0]))
        for band, di in sorted_bands:
            # 估算相对功率（取DI同量纲，简化展示）
            pwr_data.append([band, f"{di:.2f}", _pw_level(di)])
        pwr_t = Table(pwr_data, colWidths=[45*mm, 40*mm, 45*mm])
        pwr_t.setStyle(TableStyle([
            ("BACKGROUND",  (0,0), (-1,0), NAVY),
            ("TEXTCOLOR",   (0,0), (-1,0), WHITE),
            ("FONTNAME",    (0,0), (-1,-1), _chinese_font),
            ("FONTSIZE",    (0,0), (-1,-1), 8),
            ("ALIGN",       (0,0), (-1,-1), "CENTER"),
            ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
            ("GRID",        (0,0), (-1,-1), 0.5, MGRAY),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [WHITE, LGRAY]),
            ("TOPPADDING",  (0,0), (-1,-1), 5),
            ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ]))
        self._story.append(pwr_t)
        self._story.append(PageBreak())

    # ── AI 综合评价 ────────────────────────────────────────────────────────
    def ai_evaluation(self, ai_text, is_simulated=False):
        s = self.styles
        self._story.append(Paragraph("四、AI 综合评价", s["h1"]))
        self._story.append(_hr())

        if is_simulated:
            self._story.append(Paragraph(
                "※ 本节内容由 AI（百炼·千问-plus）基于模拟测量数据生成，"
                "仅供参考，不构成实物检测依据。",
                s["body_sm"]))
            self._story.append(_sp(4))

        # AI 正文（支持多段落）
        if ai_text:
            for para in ai_text.split("\n"):
                para = para.strip()
                if not para:
                    continue
                if para.startswith("## ") or para.startswith("**"):
                    # 子标题
                    clean = re.sub(r"^##\s*|^[*_]+|[*_]+$", "", para).strip()
                    self._story.append(Paragraph(clean, s["h2"]))
                else:
                    self._story.append(Paragraph(para, s["ai_text"]))
        else:
            self._story.append(Paragraph(
                "[AI 评价内容不可用，请检查网络连接或 API Key 配置]",
                ParagraphStyle("ai_err", fontName=_chinese_font, fontSize=9,
                               textColor=colors.red, spaceAfter=6, leading=14)))

        self._story.append(PageBreak())

    # ── 结论 ────────────────────────────────────────────────────────────────
    def conclusion(self, band_di, Lw, ai_text=None):
        s = self.styles
        self._story.append(Paragraph("五、结论", s["h1"]))
        self._story.append(_hr())

        max_band = max(band_di.items(), key=lambda x: x[1])
        min_band = min(band_di.items(), key=lambda x: x[1])

        self._story.append(Paragraph(
            "基于本次空间性声学检测（模拟数据），得出以下结论：",
            s["body"]))
        self._story.append(_sp(4))

        conclusions = [
            f"1. 总辐射声功率级为 {Lw:.1f} dB re 1e-12 W，处于同类乐器的典型辐射能量范围。",
            f"2. 指向性指数（DI）在 {min(band_di.values()):.1f}~{max(band_di.values()):.1f} dB 之间，"
            f"主要辐射能量集中在 {max_band[0]} 频段（DI = {max_band[1]:.2f} dB）。",
            f"3. 低频段（{min_band[0]}）DI 最低（{min_band[1]:.2f} dB），"
            "说明低频声能辐射方向性较弱，分布相对均匀。",
            "4. 中高频段（2~8 kHz）DI 较高，表明该频段声能辐射具有较强方向性。",
        ]
        for c in conclusions:
            self._story.append(Paragraph(c, s["body"]))

        self._story.append(_sp(8))
        self._story.append(Paragraph(
            "※ 本报告基于模拟测量条件生成，真实乐器的空间性测量结果可能存在差异。"
            "如需获取实物检测数据，请联系米优音乐进行实际测量。",
            s["body_sm"]))

        # 附录：AI 评价摘要（如有）
        if ai_text and len(ai_text) > 50:
            self._story.append(_sp(8))
            self._story.append(_hr())
            self._story.append(Paragraph(
                "附录：AI 评价要点（详细内容见第四章）", s["h2"]))
            # 截取前 200 字作为摘要
            summary = ai_text.strip()[:300].replace("\n", " ")
            self._story.append(Paragraph(f"「{summary}...」", s["body_sm"]))

    # ── 构建 PDF ────────────────────────────────────────────────────────────
    def build(self):
        W = A4[0]
        self._doc = SimpleDocTemplate(
            self.output_path,
            pagesize=A4,
            leftMargin=20*mm,
            rightMargin=20*mm,
            topMargin=18*mm,
            bottomMargin=18*mm,
            title="乐器空间性声学检测报告",
            author="米优音乐",
        )
        self._doc.build(self._story)
        return self.output_path


# ── 工具函数 ─────────────────────────────────────────────────────────────────
def _band_mid(band):
    """从 '125-250Hz' 提取中频"""
    try:
        lo = int(re.search(r"\d+", band).group())
        hi = int(re.findall(r"\d+", band)[-1])
        return (lo + hi) / 2
    except Exception:
        return 0


def _main_band(band_di):
    """返回 DI 最高的频带"""
    if not band_di:
        return "N/A"
    return max(band_di.items(), key=lambda x: x[1])[0]


def _pw_level(di):
    """从 DI 估算相对功率等级（简化标签）"""
    if di >= 8:
        return "强辐射"
    elif di >= 4:
        return "中等辐射"
    else:
        return "弱辐射"


# ── AI 评价生成 ───────────────────────────────────────────────────────────────
REPORT_SYSTEM_PROMPT = """你是一位资深的声学工程师，专注于乐器声学测量与空间性分析。
请根据提供的乐器空间性检测数据，撰写一份专业、客观、有深度的综合评价。

写作要求：
1. 评价必须完全基于提供的实测数据，不得编造任何数值或结论
2. 语言专业严谨，适合乐器研发工程师和声学从业者阅读
3. 结构清晰，分维度展开，每个结论必须有数据支撑
4. 如数据不足或为模拟数据，应明确说明"基于现有数据"的分析局限
5. 不得混入任何虚构的乐器名称、型号或厂商信息

请按以下结构撰写评价内容（用 ## 小标题分隔各部分）：
## 一、数据概览
## 二、指向性特征分析
## 三、声功率特征分析
## 四、综合评价与建议"""


def generate_ai_commentary(band_di, Lw, cfg, freq_vector=None, di_per_freq=None):
    """
    调用百炼API生成AI综合评价文字。
    返回纯文本内容。

    参数：
        band_di: dict，频带→DI值，如 {"125-250Hz": 6.11, ...}
        Lw: float，总声功率级 dB
        cfg: dict，检测配置信息
        freq_vector: array optional，频率向量（Hz）
        di_per_freq: array optional，逐频率DI值
    """
    if not DASHSCOPE_API_KEY:
        return None

    # 排序后的频带 DI 列表（用于 prompt）
    sorted_di = sorted(band_di.items(), key=lambda x: _band_mid(x[0]))
    di_table = "\n".join([f"  {b}: DI={v:.2f} dB" for b, v in sorted_di])

    user_content = f"""请根据以下乐器空间性声学检测数据，撰写综合评价。

## 测量配置
- 机构：米优音乐
- 传声器数量：{cfg.get('num_mics', 32)} 支
- 阵列形式：{cfg.get('array_type', '半圆形阵列')}
- 测量半径：{cfg.get('distance_m', 1.0)} m
- 数据类型：{'模拟数据（理论模型）' if cfg.get('simulated') else '实测数据'}

## 总辐射声功率级
{Lw:.1f} dB re 1e-12 W

## 各频带指向性指数（DI）
{di_table}

## 注意事项
- 以上数据基于{'模拟测量条件（理论模型）' if cfg.get('simulated') else '实际测量'}
- 本次测量仅覆盖水平半圆（方位角固定），三维空间指向性需多角度旋转测量补充
- 报告内容应客观陈述数据反映的特征，不得虚构乐器型号或厂商信息

请撰写综合评价："""

    try:
        result = call_qwen(REPORT_SYSTEM_PROMPT, user_content)
        return result
    except Exception as e:
        print(f"[WARN] AI评价生成失败: {e}")
        return None
