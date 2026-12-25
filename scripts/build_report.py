"""
Build the final course report from the cover template and saved results.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from docx import Document
from docx.document import Document as DocumentType
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


def _set_east_asia(style, font_name: str) -> None:
    """
    Implement the internal helper for set east asia.

    Args:
        style: Input parameter.
        font_name: Input parameter.
    """
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), font_name)


def _add_paragraph_style(
    document: DocumentType,
    name: str,
    *,
    size: float,
    bold: bool,
    east_asia: str,
    first_indent: float | None = None,
    space_before: float = 0,
    space_after: float = 4,
    line_spacing: float = 1.35,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
):
    """
    Implement the internal helper for add paragraph style.

    Args:
        document: Input parameter.
        name: Input parameter.
        size: Input parameter.
        bold: Input parameter.
        east_asia: Input parameter.
        first_indent: Input parameter.
        space_before: Input parameter.
        space_after: Input parameter.
        line_spacing: Input parameter.
        align: Input parameter.
    """
    style = document.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    style.base_style = document.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    style.font.bold = bold
    _set_east_asia(style, east_asia)
    style.paragraph_format.space_before = Pt(space_before)
    style.paragraph_format.space_after = Pt(space_after)
    style.paragraph_format.line_spacing = line_spacing
    style.paragraph_format.alignment = align
    if first_indent is not None:
        style.paragraph_format.first_line_indent = Pt(first_indent)
    return style


def _set_cell_text(cell, text: str) -> None:
    """
    Implement the internal helper for set cell text.

    Args:
        cell: Input parameter.
        text: Input parameter.
    """
    paragraph = cell.paragraphs[0]
    runs = list(paragraph.runs)
    if runs:
        runs[0].text = text
        for run in runs[1:]:
            run._element.getparent().remove(run._element)
    else:
        paragraph.add_run(text)


def _shade_cell(cell, fill: str) -> None:
    """
    Implement the internal helper for shade cell.

    Args:
        cell: Input parameter.
        fill: Input parameter.
    """
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    tc_pr.append(shading)


def _repeat_header(row) -> None:
    """
    Implement the internal helper for repeat header.

    Args:
        row: Input parameter.
    """
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def _format(mean: float, std: float, digits: int) -> str:
    """
    Implement the internal helper for format.

    Args:
        mean: Input parameter.
        std: Input parameter.
        digits: Input parameter.

    Returns:
        String result.
    """
    if pd.isna(mean):
        return "-"
    if pd.isna(std) or std == 0:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _add_table(
    document: DocumentType,
    rows: list[tuple[str, str, str, str]],
    header: list[str],
    caption: str,
    note: str | None = None,
) -> None:
    """
    Implement the internal helper for add table.

    Args:
        document: Input parameter.
        rows: Input parameter.
        header: Input parameter.
        caption: Input parameter.
        note: Input parameter.
    """
    cap = document.add_paragraph(style="ReportCaption")
    cap.add_run(caption)
    cap.paragraph_format.keep_with_next = True
    table = document.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    header_cells = table.rows[0].cells
    for cell, text in zip(header_cells, header, strict=True):
        _set_cell_text(cell, text)
        _shade_cell(cell, "E7E6E6")
        for paragraph in cell.paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in paragraph.runs:
                run.bold = True
    _repeat_header(table.rows[0])
    for values in rows:
        cells = table.add_row().cells
        for cell, text in zip(cells, values, strict=True):
            _set_cell_text(cell, text)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    run.font.size = Pt(8.5)
    # Keep the table font and widths compact for an A4 page.
    widths = [Inches(1.55), Inches(1.7), Inches(1.7), Inches(1.7)]
    for row in table.rows:
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
        for cell, width in zip(row.cells, widths, strict=True):
            cell.width = width
    # Prevent Word/LibreOffice from separating rows of one small table.
    for row in table.rows[:-1]:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.keep_with_next = True
    if note:
        doc_note = document.add_paragraph(style="ReportCaption")
        doc_note.add_run(note)


def _add_figure(
    document: DocumentType, path: Path, caption: str, width: float = 6.2
) -> None:
    """
    Implement the internal helper for add figure.

    Args:
        document: Input parameter.
        path: Filesystem path.
        caption: Input parameter.
        width: Input parameter.
    """
    document.add_picture(str(path), width=Inches(width))
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.paragraphs[-1].paragraph_format.keep_with_next = True
    cap = document.add_paragraph(style="ReportCaption")
    cap.add_run(caption)


def _add_body(document: DocumentType, text: str) -> None:
    """
    Implement the internal helper for add body.

    Args:
        document: Input parameter.
        text: Input parameter.
    """
    document.add_paragraph(text, style="ReportBody")


def _add_heading(document: DocumentType, text: str, level: int = 1) -> None:
    """
    Implement the internal helper for add heading.

    Args:
        document: Input parameter.
        text: Input parameter.
        level: Input parameter.
    """
    style = "ReportHeading1" if level == 1 else "ReportHeading2"
    document.add_paragraph(text, style=style)


def _row(metrics: pd.DataFrame, dataset: str, model: str, k: int) -> pd.Series:
    """
    Implement the internal helper for row.

    Args:
        metrics: Metrics dictionary.
        dataset: Dataset name.
        model: Model name or model object.
        k: Number of TabM ensemble members.

    Returns:
        Result of the operation.

    Raises:
        KeyError: Raised when the operation cannot proceed.
    """
    match = metrics[
        (metrics["dataset"] == dataset)
        & (metrics["model"] == model)
        & (metrics["k"] == k)
    ]
    if match.empty:
        raise KeyError(f"Missing result for {dataset}/{model}/k={k}")
    return match.iloc[0]


def _model_specs() -> list[tuple[str, str, int]]:
    """
    Implement the internal helper for model specs.

    Returns:
        List of results.
    """
    return [
        ("MLP", "mlp", 1),
        ("HGB", "hgb", 1),
        ("Dummy", "dummy", 1),
        ("TabM k=1", "tabm", 1),
        ("TabM k=4", "tabm", 4),
        ("TabM k=8", "tabm", 8),
        ("TabM k=16", "tabm", 16),
    ]


def build_report(
    template: Path, metrics_csv: Path, output: Path, figures_dir: Path
) -> None:
    """
    Build the final DOCX from the cover template and saved results.

    Args:
        template: Input parameter.
        metrics_csv: Input parameter.
        output: Input parameter.
        figures_dir: Input parameter.
    """
    metrics = pd.read_csv(metrics_csv)
    document = Document(str(template))

    # Keep the planted cover art and typography; replace only the
    # placeholder text.
    cover_table = document.tables[0]
    title = (
        "《TabM: Advancing Tabular Deep Learning With "
        "Parameter-Efficient Ensembling》论文复现报告"
    )
    _set_cell_text(cover_table.rows[0].cells[1], title)
    title_run = cover_table.rows[0].cells[1].paragraphs[0].runs[0]
    title_run.font.size = Pt(10.5)
    title_run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    _set_cell_text(cover_table.rows[1].cells[1], "202425310717-吴浩骏")
    _set_cell_text(cover_table.rows[2].cells[1], "202425310718-夏文轶")
    _set_cell_text(cover_table.rows[3].cells[1], "24计算机科学与技术7班")

    # A4 report margins are already set by the cover template
    # (about 2 cm).
    _add_paragraph_style(
        document,
        "ReportBody",
        size=11,
        bold=False,
        east_asia="宋体",
        first_indent=22,
        space_after=4,
        line_spacing=1.2,
    )
    _add_paragraph_style(
        document,
        "ReportHeading1",
        size=14,
        bold=True,
        east_asia="黑体",
        first_indent=None,
        space_before=12,
        space_after=6,
        line_spacing=1.2,
        align=WD_ALIGN_PARAGRAPH.LEFT,
    )
    _add_paragraph_style(
        document,
        "ReportHeading2",
        size=12,
        bold=True,
        east_asia="黑体",
        first_indent=None,
        space_before=8,
        space_after=4,
        line_spacing=1.2,
        align=WD_ALIGN_PARAGRAPH.LEFT,
    )
    _add_paragraph_style(
        document,
        "ReportCaption",
        size=9,
        bold=False,
        east_asia="宋体",
        first_indent=None,
        space_before=2,
        space_after=6,
        line_spacing=1.1,
        align=WD_ALIGN_PARAGRAPH.CENTER,
    )
    _add_paragraph_style(
        document,
        "ReportCode",
        size=9,
        bold=False,
        east_asia="宋体",
        first_indent=None,
        space_before=0,
        space_after=0,
        line_spacing=1.05,
        align=WD_ALIGN_PARAGRAPH.LEFT,
    )
    for style_name in ("ReportHeading1", "ReportHeading2"):
        document.styles[style_name].paragraph_format.keep_with_next = True
    document.styles["ReportBody"].paragraph_format.widow_control = True

    document.add_page_break()

    # Abstract
    heading = document.add_paragraph("摘  要", style="ReportHeading1")
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _add_body(
        document,
        "本文复现 ICLR 2025 论文 TabM 的核心方法：用共享的 MLP 主干和低成本的成员特定"
        "适配参数构成参数高效的集成，并比较 TabM、普通 MLP、HistGradientBoosting 与"
        "常数基线在 Adult、Covertype 和 California Housing 上的表现。实验在课程规模下"
        "使用 5 个随机种子，完成 k∈{1,4,8,16} 的消融、效率统计、成员一致性和误差分析。"
        "结果表明：树模型在三个数据集的主指标上均最强；TabM 在 Adult 上随 k 增大有很小幅的"
        "ROC-AUC 提升（0.9137→0.9163），但在 Covertype 与 California 上 k=16 未继续提升；"
        "k 增大显著增加训练时间、推理时间和峰值内存，成员之间误差相关性较高。因此，TabM 的"
        "集成收益在课程规模设置下是有限的，且明显受模型规模、数据预算与树模型基线强度影响。",
    )
    keywords = document.add_paragraph(style="ReportBody")
    keywords.paragraph_format.first_line_indent = Pt(0)
    keywords.add_run("关键词：").bold = True
    keywords.add_run("表格数据；集成学习；TabM；参数高效；课程复现")

    _add_heading(document, "1  引言")
    _add_body(
        document,
        "表格数据广泛存在于工业、医疗和社会调查等场景。梯度提升树等模型通常在中小规模"
        "表格任务上表现强，而深度学习方法需要同时兼顾性能、参数量和训练成本。TabM 的核心"
        "思想是参数高效集成：多个 MLP 共享主干，通过成员特定的缩放和适配参数并行产生 k 个"
        "预测，从而以较小的额外参数获得类似集成的效果。本文在课程规模下复现 TabM，并围绕"
        "三个问题展开：TabM 是否优于普通 MLP；集成收益是否与成员多样性有关；增大 k 是否"
        "存在收益递减。所有实验使用固定的数据划分、5 个训练种子和官方 tabm 包。",
    )

    _add_heading(document, "2  方法")
    _add_body(
        document,
        "TabM 将 k 个 MLP 集成为一个模型：输入先经过共享的数值/类别特征处理，再进入共享的"
        "MLP 主干；主干中的 BatchEnsemble 风格线性层为每个成员提供低成本的成员特定缩放，"
        "最后由 k 个成员分别输出预测。训练时对每个成员计算损失并取平均："
        "L = 1/(nk) Σ_i Σ_r ℓ(f_r(x_i), y_i)，而不是对平均预测计算损失。分类推理先对每个"
        "成员做 softmax，再在概率空间取平均；回归推理在原始尺度上平均 k 个输出。普通 MLP"
        "基线使用相同宽度、深度、dropout、优化器和训练预算，只保留一个预测头。为了隔离"
        "集成因素，本文不启用数值特征嵌入（num_embeddings=None），TabM 与 MLP 使用相同的"
        "预处理和早停规则。",
    )

    _add_heading(document, "3  实验设置")
    _add_body(
        document,
        "数据：Adult（48,842 行，14 个特征，二分类）、Covertype（581,012 行，54 个特征，"
        "7 分类）和 California Housing（20,640 行，8 个特征，回归）。三个数据集均采用固定"
        "的 64%/16%/20% 划分（划分种子 42）；Covertype 的训练集和验证集在固定划分上按类别"
        "分层保留 10%（37,186/9,296），测试集保持完整（116,203）。所有预处理（缺失值中位数、"
        "分位数变换、类别映射、回归目标标准化）只在训练集上拟合。",
    )
    _add_body(
        document,
        "模型与训练：MLP 与 TabM 统一为 2 个隐藏层、宽度 128、dropout 0.1；TabM 的 "
        "k∈{1,4,8,16}。所有神经模型使用 AdamW（lr=2e-3，weight decay=3e-4），batch size "
        "512（Adult/California）或 1024（Covertype），最大 epoch 为 40/60/20，早停耐心为 "
        "8/8/5。树模型基线为 HistGradientBoosting（max_iter=300，learning_rate=0.1，"
        "max_leaf_nodes=31，启用早停），另有先验/均值 Dummy 基线。每个设置运行 5 个随机"
        "种子（0–4），仅用验证集做早停，测试集在模型固定后评估一次。分类报告 ROC-AUC、"
        "Macro-F1、Accuracy、LogLoss、ECE；回归报告 RMSE、MAE、R²；效率报告参数量、训练"
        "时间、单样本推理时间和峰值内存。实验在 Windows 11、Python 3.12、CPU-only "
        "PyTorch 2.15 上完成。",
    )

    _add_heading(document, "4  结果与分析")
    _add_heading(document, "4.1  主结果", level=2)
    specs = _model_specs()

    adult_rows = []
    for label, model, k in specs:
        row = _row(metrics, "adult", model, k)
        adult_rows.append(
            (
                label,
                _format(row["test_roc_auc"], row.get("test_roc_auc_std"), 4),
                _format(row["test_macro_f1"], row.get("test_macro_f1_std"), 4),
                _format(row["test_accuracy"], row.get("test_accuracy_std"), 4),
            )
        )
    _add_table(
        document,
        adult_rows,
        ["模型", "ROC-AUC ↑", "Macro-F1 ↑", "Accuracy ↑"],
        "表 1  Adult 测试集结果（5 个种子的均值±标准差；Dummy 为单次运行）",
    )

    covertype_rows = []
    for label, model, k in specs:
        row = _row(metrics, "covertype", model, k)
        covertype_rows.append(
            (
                label,
                _format(row["test_accuracy"], row.get("test_accuracy_std"), 4),
                _format(row["test_macro_f1"], row.get("test_macro_f1_std"), 4),
                _format(row["test_roc_auc"], row.get("test_roc_auc_std"), 4),
            )
        )
    _add_table(
        document,
        covertype_rows,
        ["模型", "Accuracy ↑", "Macro-F1 ↑", "ROC-AUC ↑"],
        "表 2  Covertype 测试集结果（5 个种子的均值±标准差；Dummy 为单次运行）",
    )

    california_rows = []
    for label, model, k in specs:
        row = _row(metrics, "california", model, k)
        california_rows.append(
            (
                label,
                _format(row["test_rmse"], row.get("test_rmse_std"), 1),
                _format(row["test_mae"], row.get("test_mae_std"), 1),
                _format(row["test_r2"], row.get("test_r2_std"), 4),
            )
        )
    _add_table(
        document,
        california_rows,
        ["模型", "RMSE ↓", "MAE ↓", "R² ↑"],
        "表 3  California Housing 测试集结果（5 个种子的均值±标准差；Dummy 为单次运行）",
    )

    _add_body(
        document,
        "HGB 在三个数据集的主指标上均最强：Adult 的 ROC-AUC 为 0.9283，Covertype 的 "
        "Macro-F1 为 0.7062，California 的 RMSE 为 45296.9。普通 MLP 与 TabM 的差距较小。"
        "在 Adult 上，TabM k=16 的 ROC-AUC 为 0.9163，比 MLP 的 "
        "0.9137 高 0.0026，Macro-F1"
        "也略高；在 Covertype 上，TabM k=4 的 Macro-F1 为 0.6350，"
        "是 TabM 在测试集上的最高结果，但"
        "k=16 降至 0.6101；在 California 上，TabM k=8 的 RMSE 为 "
        "50273.2，k=16 为 50415.8。Covertype 上 HGB 的 "
        "Accuracy/Macro-F1 更强，而 TabM/MLP 的 ROC-AUC 更高（TabM k=1 "
        "为 0.9591），说明不同指标对模型的排序不同。Dummy 基线接近随机或均值预测，明显弱于"
        "其他模型。文中的“最高”只是测试集结果描述；早停和模型选择只使用验证集，测试集不参与"
        "调参或选模。",
    )

    _add_heading(document, "4.2  k 消融与效率", level=2)
    _add_body(
        document,
        "图 1 展示了 k 的影响。Adult 上 ROC-AUC 随 k 从 1 到 16 小幅单调上升（0.9137→"
        "0.9163），但提升很小；Covertype 和 California 上 k=8/16 都没有继续提升，说明在"
        "当前小模型和固定预算下，更多成员没有带来稳定的性能收益。图 2 展示了效率代价："
        "Adult 训练时间从 k=1 的约 6.1 秒增至 k=16 的约 107.7 秒，Covertype 从 5.2 秒增至"
        "63.0 秒，California 从 6.4 秒增至 64.3 秒；参数量、推理时间和峰值内存也随 k 上升"
        "（Covertype k=16 峰值内存约 918 MB）。因此，增大 k 的成本是确定的，而性能收益并不"
        "稳定，呈现出明显的收益递减。",
    )
    _add_figure(
        document,
        figures_dir / "performance_vs_k.png",
        "图 1  三个数据集上 TabM 的 k 消融（均值±标准差，虚线为 MLP/HGB 基线）",
    )
    _add_figure(
        document,
        figures_dir / "efficiency_vs_k.png",
        "图 2  TabM 的训练时间、推理时间、参数量和峰值内存随 k 的变化",
    )

    _add_heading(document, "4.3  误差与成员分析", level=2)
    _add_body(
        document,
        "图 3 显示误差主要集中在困难类别和极端目标值。Covertype 上 TabM k=16 对少数类召回"
        "较低：class 4 为 0.137（HGB 0.431），class 5 为 0.352（HGB 0.586）；Adult 正类"
        "召回为 0.618（HGB 0.653）；California 高房价 Q4 的 RMSE 最大（TabM 约 77013，"
        "HGB 约 68595）。图 4 显示 k=16 成员之间的错误相关性较高：Adult 约 0.88、Covertype "
        "约 0.81、California 约 0.97；集成相对成员平均的提升较小（例如 Adult 准确率 "
        "0.8635 vs 0.8614）。成员间多样性不足，可能是 TabM 在当前设置下收益有限的原因之一。",
    )
    _add_figure(
        document,
        figures_dir / "error_analysis.png",
        "图 3  HGB 与 TabM k=16 的逐类召回和 California 目标四分位误差",
    )
    _add_figure(
        document,
        figures_dir / "member_analysis.png",
        "图 4  TabM k=16 的成员平均与集成表现及成员多样性",
    )

    _add_heading(document, "5  讨论与局限")
    _add_body(
        document,
        "假设检验：H1（TabM 优于 MLP）仅在部分设置下得到弱支持，且树模型基线整体更强；"
        "H2（收益来自成员多样性）只得到部分支持，成员错误相关较高；H3（k 增大边际递减）"
        "在效率上得到支持，但性能并非单调提升。",
    )
    _add_body(
        document,
        "课程规模的限制包括：MLP/TabM 使用 2×128 的小模型（论文默认更大）；未启用数值特征"
        "嵌入；Covertype 训练/验证各子采样 10%；超参数固定而非大规模搜索；CPU-only 环境；"
        "HGB 在当前 Windows 沙箱中采用单线程路径。因此，本文结果只用于课程规模的相对比较，"
        "不能直接等同于论文的完整实验数字。后续可在更宽模型、特征嵌入、更多数据预算和完整"
        "超参数搜索下验证这些结论。",
    )

    _add_heading(document, "6  结论")
    _add_body(
        document,
        "本文在三个表格数据集上完成了 TabM 的课程规模复现。结果表明：TabM 可以与普通 MLP "
        "相当或略优，但在这个小模型、固定预算和强树模型基线的设置下，集成带来的收益有限；"
        "增大 k 的成本显著上升，性能没有持续提升；成员误差高度相关，少数类和极端目标值的"
        "误差是主要失败模式。对课程项目而言，这些结果为理解参数高效集成的收益与代价提供了"
        "可复现的实验证据。",
    )

    _add_heading(document, "参考文献")
    references = [
        "[1] Gorishniy Y, et al. TabM: Advancing Tabular Deep Learning With "
        "Parameter-Efficient Ensembling. ICLR 2025. arXiv:2410.24210.",
        "[2] Yandex Research. TabM official code. "
        "https://github.com/yandex-research/tabm",
        "[3] Becker B, Kohavi R. Adult dataset. UCI Machine Learning "
        "Repository; OpenML dataset 1590.",
        "[4] Blackard J, Dean D. Covertype dataset. UCI Machine Learning "
        "Repository; OpenML dataset 1596.",
        "[5] Pace R K, Barry R. Sparse Spatial Autoregressions. Statistics & "
        "Probability Letters, 1997. (California Housing)",
        "[6] Friedman J H. Greedy Function Approximation: A Gradient Boosting "
        "Machine. Annals of Statistics, 2001.",
        "[7] scikit-learn developers. HistGradientBoostingClassifier / "
        "Regressor documentation. https://scikit-learn.org",
    ]
    for reference in references:
        paragraph = document.add_paragraph(reference, style="ReportBody")
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.left_indent = Pt(0)
        paragraph.paragraph_format.space_after = Pt(2)

    _add_heading(document, "附录 A  复现命令")
    commands = [
        "python scripts/download_data.py --config configs/default.yaml",
        "python -m tabm_project.cli prepare --config configs/default.yaml",
        "python -m tabm_project.cli run-all --config configs/default.yaml",
        "python scripts/aggregate_results.py --config configs/default.yaml",
        "python scripts/make_figures.py --config configs/default.yaml",
        "python scripts/error_analysis.py --config configs/default.yaml",
        "ruff check .",
        "pytest -q",
    ]
    for command in commands:
        document.add_paragraph(command, style="ReportCode")

    _add_heading(document, "附录 B  小组分工与生成式 AI 使用说明")
    _add_body(
        document,
        "小组成员：吴浩骏（202425310717）、夏文轶（202425310718），24计算机科学与技术7班。",
    )
    _add_body(
        document,
        "分工与工作量：吴浩骏（202425310717）主要负责项目统筹、代码实现、实验运行、"
        "结果分析与报告整理，工作量占 50%；夏文轶（202425310718）主要负责数据准备、"
        "实验复核、图表核对、答辩材料与文档校对，工作量占 50%。两人共同参与最终"
        "结果核对与报告定稿。",
    )
    _add_body(
        document,
        "生成式 AI 使用说明：本项目使用生成式 AI 辅助代码编写、调试、数据准备、图表整理和"
        "文档排版；实验由本地代码运行，测试结果与主要结论由小组成员核验。提交者需对代码、"
        "结果和文字的正确性承担责任。",
    )
    _add_body(
        document,
        "复现材料：代码仓库为 tabm-course-project（实验版本 v0.2.1，最终提交版本 "
        "v1.1.0），完整结果见 results/README.md、results/summary/main_results.csv "
        "和 results/figures/；逐运行代码版本映射见 results/run_manifest.csv。",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(output))


def main() -> None:
    """
    Parse CLI arguments and build the report.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True, type=Path)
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
    build_report(args.template, args.metrics, args.output, args.figures)


if __name__ == "__main__":
    main()
