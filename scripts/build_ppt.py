"""
Build a concise defense deck from the saved TabM results.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.presentation import Presentation as PresentationType
from pptx.slide import Slide
from pptx.util import Inches, Pt

NAVY = RGBColor(15, 42, 67)
TEAL = RGBColor(31, 138, 138)
ORANGE = RGBColor(224, 138, 30)
LIGHT = RGBColor(242, 245, 247)
MID = RGBColor(225, 232, 237)
GRAY = RGBColor(86, 100, 112)
WHITE = RGBColor(255, 255, 255)
DARK = RGBColor(32, 42, 52)
FONT = "Microsoft YaHei"


def _set_font(
    run, size: float, *, bold: bool = False, color=NAVY, name: str = FONT
) -> None:
    """
    Implement the internal helper for set font.

    Args:
        run: Input parameter.
        size: Input parameter.
        bold: Input parameter.
        color: Input parameter.
        name: Input parameter.
    """
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    ea = rpr.find(qn("a:ea"))
    if ea is None:
        ea = rpr.makeelement(qn("a:ea"), {})
        rpr.append(ea)
    ea.set("typeface", name)


def add_text(
    slide: Slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    size: float = 16,
    *,
    bold: bool = False,
    color: RGBColor = NAVY,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    name: str = FONT,
    anchor: MSO_ANCHOR = MSO_ANCHOR.TOP,
) -> Any:
    """
    Add a wrapped text box; newlines create separate paragraphs.

    Args:
        slide: Input parameter.
        x: First value or tensor.
        y: Second value or tensor.
        w: Input parameter.
        h: Input parameter.
        text: Input parameter.
        size: Input parameter.
        bold: Input parameter.
        color: Input parameter.
        align: Input parameter.
        name: Input parameter.
        anchor: Input parameter.

    Returns:
        Result of the operation.
    """
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for index, line in enumerate(text.split("\n")):
        paragraph = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        paragraph.alignment = align
        run = paragraph.add_run()
        run.text = line
        _set_font(run, size, bold=bold, color=color, name=name)
    return box


def add_bullets(
    slide: Slide,
    x: float,
    y: float,
    w: float,
    h: float,
    items: list[str],
    *,
    size: float = 16,
    color: RGBColor = DARK,
    space_after: float = 7,
    bullet: str = "• ",
) -> None:
    """
    Add a bulleted text box.

    Args:
        slide: Input parameter.
        x: First value or tensor.
        y: Second value or tensor.
        w: Input parameter.
        h: Input parameter.
        items: Input parameter.
        size: Input parameter.
        color: Input parameter.
        space_after: Input parameter.
        bullet: Input parameter.
    """
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for index, item in enumerate(items):
        paragraph = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        paragraph.space_after = Pt(space_after)
        paragraph.line_spacing = 1.12
        run = paragraph.add_run()
        run.text = f"{bullet}{item}"
        _set_font(run, size, color=color)


def add_rect(
    slide: Slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: RGBColor,
    *,
    line: RGBColor | None = None,
    radius: bool = False,
) -> Any:
    """
    Add a filled rectangle or rounded rectangle.

    Args:
        slide: Input parameter.
        x: First value or tensor.
        y: Second value or tensor.
        w: Input parameter.
        h: Input parameter.
        fill: Input parameter.
        line: Input parameter.
        radius: Input parameter.

    Returns:
        Result of the operation.
    """
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(
        shape_type, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(1)
    if radius:
        shape.adjustments[0] = 0.08
    return shape


def add_card(
    slide: Slide,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    *,
    accent: RGBColor = TEAL,
    title_size: float = 17,
    body_size: float = 13,
) -> None:
    """
    Add a light card with an accent bar, title and body.

    Args:
        slide: Input parameter.
        x: First value or tensor.
        y: Second value or tensor.
        w: Input parameter.
        h: Input parameter.
        title: Input parameter.
        body: Input parameter.
        accent: Input parameter.
        title_size: Input parameter.
        body_size: Input parameter.
    """
    add_rect(slide, x, y, w, h, LIGHT, radius=True)
    add_rect(slide, x, y, 0.08, h, accent)
    add_text(
        slide,
        x + 0.25,
        y + 0.15,
        w - 0.4,
        0.4,
        title,
        title_size,
        bold=True,
        color=NAVY,
    )
    add_text(
        slide,
        x + 0.25,
        y + 0.65,
        w - 0.4,
        h - 0.75,
        body,
        body_size,
        color=DARK,
    )


def add_arrow(
    slide: Slide, x1: float, y1: float, x2: float, y2: float
) -> None:
    """
    Add a right-pointing arrow between two points.

    Args:
        slide: Input parameter.
        x1: Input parameter.
        y1: Input parameter.
        x2: Input parameter.
        y2: Input parameter.
    """
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RIGHT_ARROW,
        Inches(x1),
        Inches(y1),
        Inches(x2 - x1),
        Inches(y2 - y1),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = TEAL
    shape.line.fill.background()


def add_footer(slide: Slide, index: int, total: int) -> None:
    """
    Add a footer and slide counter.

    Args:
        slide: Input parameter.
        index: Input parameter.
        total: Input parameter.
    """
    add_rect(slide, 0, 7.12, 13.333, 0.02, MID)
    add_text(
        slide,
        0.55,
        7.18,
        8.2,
        0.22,
        "TabM 课程规模复现 · 吴浩骏 / 夏文轶",
        9,
        color=GRAY,
    )
    add_text(
        slide,
        11.6,
        7.18,
        1.2,
        0.22,
        f"{index}/{total}",
        9,
        color=GRAY,
        align=PP_ALIGN.RIGHT,
    )


def content_slide(prs: PresentationType, title: str) -> Slide:
    """
    Create a blank content slide with the common title and accent.

    Args:
        prs: Input parameter.
        title: Input parameter.

    Returns:
        Result of the operation.
    """
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_rect(slide, 0, 0, 0.14, 7.5, NAVY)
    add_text(slide, 0.55, 0.28, 12.2, 0.6, title, 27, bold=True, color=NAVY)
    add_rect(slide, 0.58, 0.98, 1.2, 0.05, TEAL)
    return slide


def _metric(
    metrics: pd.DataFrame, dataset: str, model: str, k: int, column: str
) -> float:
    """
    Implement the internal helper for metric.

    Args:
        metrics: Metrics dictionary.
        dataset: Dataset name.
        model: Model name or model object.
        k: Number of TabM ensemble members.
        column: Input parameter.

    Returns:
        Computed numeric value.

    Raises:
        KeyError: Raised when the operation cannot proceed.
    """
    row = metrics[
        (metrics["dataset"] == dataset)
        & (metrics["model"] == model)
        & (metrics["k"] == k)
    ]
    if row.empty:
        raise KeyError((dataset, model, k))
    return float(row.iloc[0][column])


def build_deck(metrics_csv: Path, figures: Path, output: Path) -> None:
    """
    Build the nine-slide defense deck from saved metrics and figures.

    Args:
        metrics_csv: Input parameter.
        figures: Input parameter.
        output: Input parameter.
    """
    metrics = pd.read_csv(metrics_csv)
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    prs.core_properties.title = "TabM 课程规模复现答辩"
    prs.core_properties.author = "吴浩骏、夏文轶"
    prs.core_properties.subject = "深度学习课程项目"

    # 1. Title slide
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_rect(slide, 0, 0, 13.333, 7.5, NAVY)
    add_rect(slide, 0.75, 0.65, 2.3, 0.42, TEAL, radius=True)
    add_text(
        slide,
        0.95,
        0.72,
        1.9,
        0.25,
        "项目 5 · TabM",
        12,
        bold=True,
        color=WHITE,
    )
    add_text(
        slide,
        0.75,
        2.05,
        11.8,
        1.0,
        "TabM 课程规模复现",
        44,
        bold=True,
        color=WHITE,
    )
    add_text(
        slide,
        0.78,
        3.1,
        11.6,
        0.55,
        "参数高效表格集成在三个公开数据集上的实验分析",
        21,
        color=RGBColor(205, 220, 230),
    )
    add_text(
        slide,
        0.78,
        3.78,
        11.8,
        0.4,
        "ICLR 2025 · TabM: Advancing Tabular Deep Learning With "
        "Parameter-Efficient Ensembling",
        12,
        color=RGBColor(170, 190, 205),
    )
    add_rect(slide, 0.78, 4.55, 3.0, 0.06, TEAL)
    add_text(
        slide,
        0.78,
        5.3,
        8.5,
        0.35,
        "吴浩骏  202425310717      夏文轶  202425310718",
        16,
        bold=True,
        color=WHITE,
    )
    add_text(
        slide,
        0.78,
        5.78,
        8.5,
        0.35,
        "24计算机科学与技术7班 · 《深度学习》课程项目",
        14,
        color=RGBColor(190, 205, 215),
    )
    add_text(
        slide,
        0.78,
        6.35,
        5.0,
        0.3,
        "2026 年 12 月",
        12,
        color=RGBColor(160, 180, 195),
    )
    slide.notes_slide.notes_text_frame.text = (
        "开场：说明我们选择项目5，复现ICLR 2025的TabM，并完成课程规模的"
        "93次实验、汇总和误差分析。"
    )

    # 2. Research question
    slide = content_slide(prs, "研究问题：TabM 的集成收益有多大？")
    add_bullets(
        slide,
        0.65,
        1.35,
        6.0,
        2.1,
        [
            "表格数据：梯度提升树强，深度模型需兼顾性能与成本",
            "普通深度集成：训练 k 个独立 MLP，参数和计算成本高",
            "TabM：共享主干 + 成员特定低成本适配，一次输出 k 个预测",
        ],
        size=16,
    )
    cards = [
        ("H1 性能", "TabM(k>1) 是否优于\n同预算 MLP？"),
        ("H2 机制", "收益是否来自\n成员多样性？"),
        ("H3 规模", "k 增大是否\n边际递减？"),
    ]
    x_positions = [0.65, 4.55, 8.45]
    for (title, body), x in zip(cards, x_positions, strict=True):
        add_card(
            slide,
            x,
            3.75,
            3.55,
            1.55,
            title,
            body,
            accent=TEAL if x != 8.45 else ORANGE,
            title_size=16,
            body_size=14,
        )
    add_text(
        slide,
        0.65,
        5.75,
        12.0,
        0.35,
        "课程规模：3 个数据集 · 5 个随机种子 · k ∈ {1, 4, 8, 16}",
        16,
        bold=True,
        color=NAVY,
    )
    add_text(
        slide,
        0.65,
        6.25,
        12.0,
        0.35,
        "目标：在相同数据划分和训练预算下，比较 TabM、MLP、HGB 的表现与代价。",
        14,
        color=GRAY,
    )
    add_footer(slide, 2, 9)

    # 3. Method
    slide = content_slide(prs, "方法：一个模型里放 k 个 MLP")
    boxes = [
        (0.65, 1.55, 2.45, 1.35, "输入", "数值 + 类别特征"),
        (3.55, 1.55, 3.0, 1.35, "共享 MLP 主干", "2 层 × 128 · dropout 0.1"),
        (7.0, 1.55, 2.9, 1.35, "k 个成员预测", "低成本的成员特定缩放"),
        (10.35, 1.55, 2.35, 1.35, "平均预测", "分类平均概率\n回归平均输出"),
    ]
    for x, y, w, h, title, body in boxes:
        add_rect(slide, x, y, w, h, LIGHT, radius=True)
        add_text(
            slide,
            x + 0.15,
            y + 0.18,
            w - 0.3,
            0.35,
            title,
            16,
            bold=True,
            color=NAVY,
        )
        add_text(
            slide, x + 0.15, y + 0.62, w - 0.3, h - 0.7, body, 12, color=DARK
        )
    add_arrow(slide, 3.1, 2.05, 3.55, 2.2)
    add_arrow(slide, 6.55, 2.05, 7.0, 2.2)
    add_arrow(slide, 9.9, 2.05, 10.35, 2.2)
    add_text(
        slide,
        0.65,
        3.35,
        12.0,
        0.35,
        "训练：对 k 个成员分别计算损失并平均，而不是对平均预测计算损失。",
        15,
        color=DARK,
    )
    add_text(
        slide,
        0.65,
        3.82,
        12.0,
        0.35,
        "推理：分类先 softmax 再平均概率；回归在原始尺度平均 k 个输出。",
        15,
        color=DARK,
    )
    add_rect(slide, 0.65, 4.55, 12.0, 1.4, LIGHT, radius=True)
    add_text(
        slide, 0.9, 4.75, 11.5, 0.35, "课程规模设置", 16, bold=True, color=NAVY
    )
    add_text(
        slide,
        0.9,
        5.2,
        11.5,
        0.55,
        "MLP 与 TabM 统一 2×128；num_embeddings=None；"
        "使用官方 TabM 包；相同优化器、batch size、epoch 与早停规则。",
        13,
        color=DARK,
    )
    add_footer(slide, 3, 9)

    # 4. Data and setup
    slide = content_slide(prs, "数据与实验设置")
    datasets = [
        (
            "Adult",
            "二分类 · 48,842 行 · 14 特征",
            "训练/验证/测试\n31,258 / 7,815 / 9,769\n主指标：ROC-AUC",
        ),
        (
            "Covertype",
            "7 分类 · 581,012 行 · 54 特征",
            "训练/验证/测试\n37,186 / 9,296 / 116,203\n训练/验证 10% 分层子采样",
        ),
        (
            "California",
            "回归 · 20,640 行 · 8 特征",
            "训练/验证/测试\n13,209 / 3,303 / 4,128\n主指标：RMSE",
        ),
    ]
    x_positions = [0.65, 4.55, 8.45]
    for (name, subtitle, body), x in zip(datasets, x_positions, strict=True):
        add_rect(slide, x, 1.35, 3.55, 2.35, LIGHT, radius=True)
        add_text(
            slide, x + 0.2, 1.55, 3.1, 0.35, name, 19, bold=True, color=NAVY
        )
        add_text(slide, x + 0.2, 1.98, 3.1, 0.35, subtitle, 12, color=TEAL)
        add_text(slide, x + 0.2, 2.45, 3.15, 0.95, body, 12, color=DARK)
    add_bullets(
        slide,
        0.65,
        4.1,
        12.0,
        2.0,
        [
            "5 个训练种子（0–4）；固定 64/16/20 划分；验证集早停，测试集只评估一次。",
            "预处理的缺失值、分位数变换、类别映射和回归目标统计只在训练集拟合。",
            "报告 Accuracy / Macro-F1 / ROC-AUC / LogLoss / ECE、"
            "RMSE / MAE / R²。",
            "效率：参数量、训练时间、单样本推理时间、峰值内存；Windows 11 / CPU / PyTorch 2.15。",
        ],
        size=13.5,
        space_after=4,
    )
    add_footer(slide, 4, 9)

    # 5. Main results
    slide = content_slide(prs, "主结果：HGB 最强，TabM 小幅提升")
    table = slide.shapes.add_table(
        4, 4, Inches(0.65), Inches(1.35), Inches(11.9), Inches(2.0)
    ).table
    table.columns[0].width = Inches(3.4)
    table.columns[1].width = Inches(2.7)
    table.columns[2].width = Inches(2.7)
    table.columns[3].width = Inches(3.1)
    headers = ["指标", "MLP", "HGB", "TabM k=16"]
    for c, text in enumerate(headers):
        cell = table.cell(0, c)
        cell.text = text
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        for paragraph in cell.text_frame.paragraphs:
            paragraph.alignment = PP_ALIGN.CENTER
            for run in paragraph.runs:
                _set_font(run, 14, bold=True, color=WHITE)
    values = [
        (
            "Adult · ROC-AUC ↑",
            _metric(metrics, "adult", "mlp", 1, "test_roc_auc"),
            _metric(metrics, "adult", "hgb", 1, "test_roc_auc"),
            _metric(metrics, "adult", "tabm", 16, "test_roc_auc"),
        ),
        (
            "Covertype · Macro-F1 ↑",
            _metric(metrics, "covertype", "mlp", 1, "test_macro_f1"),
            _metric(metrics, "covertype", "hgb", 1, "test_macro_f1"),
            _metric(metrics, "covertype", "tabm", 16, "test_macro_f1"),
        ),
        (
            "California · RMSE ↓",
            _metric(metrics, "california", "mlp", 1, "test_rmse"),
            _metric(metrics, "california", "hgb", 1, "test_rmse"),
            _metric(metrics, "california", "tabm", 16, "test_rmse"),
        ),
    ]
    for r, (label, mlp, hgb, tabm) in enumerate(values, start=1):
        digits = 1 if "RMSE" in label else 4
        row = [
            label,
            f"{mlp:.{digits}f}",
            f"{hgb:.{digits}f}",
            f"{tabm:.{digits}f}",
        ]
        for c, text in enumerate(row):
            cell = table.cell(r, c)
            cell.text = text
            cell.fill.solid()
            cell.fill.fore_color.rgb = LIGHT if r % 2 else WHITE
            for paragraph in cell.text_frame.paragraphs:
                paragraph.alignment = PP_ALIGN.CENTER
                for run in paragraph.runs:
                    _set_font(run, 13, color=DARK, bold=(c == 0 or c == 2))
    add_bullets(
        slide,
        0.65,
        3.75,
        12.0,
        2.2,
        [
            "HGB 在三个数据集的主指标上均最强：Adult 0.9283 · "
            "Covertype 0.7062 · California 45296.9。",
            "TabM 在 Adult 上比 MLP 高 0.0026；但 Covertype/California 上 k=16 没有优势。",
            "测试集上 TabM 最高：Covertype k=4（Macro-F1 0.6350）；"
            "California k=8（RMSE 50273.2）。",
            "指标排序会分化：Covertype 上 HGB 的 Macro-F1 更强，TabM/MLP 的 ROC-AUC 更高。",
        ],
        size=13.5,
        space_after=4,
    )
    add_text(
        slide,
        0.65,
        6.2,
        12.0,
        0.3,
        "表中为 5 个训练种子的均值；完整均值±标准差见报告与 results/summary。",
        11,
        color=GRAY,
    )
    add_footer(slide, 5, 9)

    # 6. k ablation and efficiency
    slide = content_slide(prs, "k 消融：性能收益有限，效率成本上升")
    slide.shapes.add_picture(
        str(figures / "performance_vs_k.png"),
        Inches(1.05),
        Inches(1.15),
        width=Inches(11.2),
    )
    slide.shapes.add_picture(
        str(figures / "efficiency_vs_k.png"),
        Inches(1.05),
        Inches(4.28),
        width=Inches(11.2),
    )
    add_text(
        slide,
        0.65,
        6.75,
        12.0,
        0.3,
        "k 从 1 增到 16：训练时间、推理时间和峰值内存明显上升；"
        "性能提升很小，且在 Covertype/California 上不单调。",
        12,
        color=GRAY,
    )
    add_footer(slide, 6, 9)

    # 7. Error and member analysis
    slide = content_slide(prs, "误差与成员分析：难类与高值尾部误差更大")
    slide.shapes.add_picture(
        str(figures / "error_analysis.png"),
        Inches(0.55),
        Inches(1.2),
        width=Inches(6.1),
    )
    slide.shapes.add_picture(
        str(figures / "member_analysis.png"),
        Inches(6.75),
        Inches(1.2),
        width=Inches(6.1),
    )
    add_bullets(
        slide,
        0.65,
        3.25,
        12.0,
        2.8,
        [
            "Covertype 少数类召回低：class 4 为 0.137（HGB 0.431）、"
            "class 5 为 0.352（HGB 0.586）。",
            "California 高房价 Q4 的 RMSE 最大：TabM k=16 约 77013，HGB 约 68595。",
            "成员错误相关性高：Adult ≈ 0.88、Covertype ≈ 0.81、California ≈ 0.97。",
            "成员平均 vs 集成：Adult 准确率 0.8614 vs 0.8635，集成增益有限；成员多样性不足。",
        ],
        size=14,
        space_after=6,
    )
    add_text(
        slide,
        0.65,
        6.35,
        12.0,
        0.35,
        "结论：在当前设置下，TabM 的集成收益主要受成员相关性和小模型预算限制。",
        13,
        bold=True,
        color=NAVY,
    )
    add_footer(slide, 7, 9)

    # 8. Conclusion and limitations
    slide = content_slide(prs, "结论与局限")
    add_card(
        slide,
        0.65,
        1.3,
        5.9,
        3.9,
        "结论",
        "• HGB 在三个主指标上最强。\n"
        "• TabM 在 Adult 上小幅优于 MLP；在 Covertype/California 上 k=16 无优势。\n"
        "• k 增大：成本明显上升，性能增益有限且不单调。\n"
        "• 成员相关性高，难类和极端目标值误差更大。",
        accent=TEAL,
        title_size=20,
        body_size=14,
    )
    add_card(
        slide,
        6.8,
        1.3,
        5.9,
        3.9,
        "课程规模限制",
        "• MLP/TabM 使用 2×128 小模型（论文默认更大）。\n"
        "• 未启用数值特征嵌入。\n"
        "• Covertype 训练/验证各子采样 10%。\n"
        "• 超参数固定；CPU-only 环境。\n"
        "• 结果不能直接等同论文完整实验数字。",
        accent=ORANGE,
        title_size=20,
        body_size=14,
    )
    add_text(
        slide,
        0.65,
        5.55,
        12.0,
        0.4,
        "假设检验：H1 部分支持 · H2 部分支持 · H3 成本支持、性能不单调",
        17,
        bold=True,
        color=NAVY,
    )
    add_text(
        slide,
        0.65,
        6.15,
        12.0,
        0.35,
        "下一步：更宽模型、特征嵌入、更多数据预算与完整超参数搜索。",
        14,
        color=GRAY,
    )
    add_footer(slide, 8, 9)

    # 9. Reproduction and close
    slide = content_slide(prs, "复现与交付")
    add_rect(slide, 0.65, 1.3, 7.2, 3.25, NAVY, radius=True)
    code = (
        "python scripts/download_data.py --config configs/default.yaml\n"
        "python -m tabm_project.cli prepare --config configs/default.yaml\n"
        "python -m tabm_project.cli run-all --config configs/default.yaml\n"
        "python scripts/aggregate_results.py --config configs/default.yaml\n"
        "python scripts/make_figures.py --config configs/default.yaml\n"
        "python scripts/error_analysis.py --config configs/default.yaml"
    )
    add_text(
        slide, 0.95, 1.55, 6.6, 2.7, code, 11, color=WHITE, name="Consolas"
    )
    add_text(slide, 8.25, 1.4, 4.2, 0.4, "交付", 20, bold=True, color=NAVY)
    add_bullets(
        slide,
        8.25,
        1.95,
        4.2,
        2.2,
        [
            "仓库 tag：v1.1.0（实验 v0.2.1）",
            "93 次运行 · 21 行汇总 · 6 张图",
            "Ruff 通过 · pytest 16 项通过",
            "报告与 PPT 位于 paper/",
        ],
        size=14,
        space_after=6,
        bullet="✓ ",
    )
    add_text(
        slide,
        0.65,
        5.05,
        12.0,
        0.35,
        "生成式 AI 辅助代码、图表与文档整理；实验由本地代码运行，结果由小组核验。",
        13,
        color=GRAY,
    )
    add_text(slide, 0.65, 5.7, 12.0, 0.8, "谢谢！", 40, bold=True, color=TEAL)
    add_text(
        slide,
        0.65,
        6.55,
        12.0,
        0.3,
        "吴浩骏 · 202425310717    夏文轶 · 202425310718    24计算机科学与技术7班",
        12,
        color=GRAY,
    )
    add_footer(slide, 9, 9)

    output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output))


def main() -> None:
    """
    Parse command-line arguments and build the defense deck.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        default=Path("results/summary/main_results.csv"),
        type=Path,
    )
    parser.add_argument(
        "--figures", default=Path("results/figures"), type=Path
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build_deck(args.metrics, args.figures, args.output)


if __name__ == "__main__":
    main()
