from __future__ import annotations

import io
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.schemas.analysis import AnalysisResponse
from app.services.storage import artifact_path


def _verdict_color(verdict: str) -> colors.Color:
    if verdict == "Authentic":
        return colors.HexColor("#059669")
    if verdict == "Suspicious":
        return colors.HexColor("#d97706")
    if verdict == "Inconclusive":
        return colors.HexColor("#4f46e5")
    return colors.HexColor("#dc2626")


def build_forensic_pdf(analysis: AnalysisResponse) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"VeriLens Forensic Report — {analysis.filename}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "VLTitle",
        parent=styles["Heading1"],
        fontSize=20,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "VLSub",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "VLH2",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "VLBody",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1e293b"),
    )
    mono_style = ParagraphStyle(
        "VLMono",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=7.5,
        textColor=colors.HexColor("#334155"),
    )

    story = []
    story.append(Paragraph("VeriLens AI — Digital Media Forensic Report", title_style))
    story.append(
        Paragraph(
            f"Case ID: {escape(analysis.id)}  |  Generated: {analysis.created_at.strftime('%Y-%m-%d %H:%M UTC')}  |  Multimodal Deepfake Detection Platform",
            subtitle_style,
        )
    )

    vc = _verdict_color(analysis.verdict)
    verdict_tbl = Table(
        [
            [
                Paragraph(f"<b>VERDICT: {escape(analysis.verdict.upper())}</b>", ParagraphStyle("V", fontSize=13, textColor=colors.white)),
                Paragraph(
                    f"<b>Authenticity Score:</b> {analysis.authenticity_score:.1f} / 100<br/>"
                    f"<b>Fake Probability:</b> {analysis.fake_probability * 100:.1f}%<br/>"
                    f"<b>Confidence / Agreement:</b> {analysis.confidence * 100:.0f}% / {analysis.agreement_score * 100:.0f}%",
                    ParagraphStyle("VR", fontSize=8.5, leading=12, textColor=colors.white),
                ),
            ]
        ],
        colWidths=[92 * mm, 86 * mm],
    )
    verdict_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), vc),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(verdict_tbl)
    story.append(Spacer(1, 6))
    story.append(Paragraph(escape(analysis.summary), body_style))

    # Chain of Custody / File Metadata
    story.append(Paragraph("Evidence Integrity & File Metadata", h2_style))
    dims = (
        f"{analysis.width} × {analysis.height} px"
        if analysis.width and analysis.height
        else (f"{analysis.duration_sec:.1f} s" if analysis.duration_sec else "N/A")
    )
    meta_rows = [
        ["Filename", escape(analysis.filename), "Media Type", analysis.media_type.upper()],
        ["File Size", f"{analysis.file_size_bytes / 1024:.1f} KB", "Dimensions / Length", dims],
        ["Processing Time", f"{analysis.processing_ms} ms", "Risk Level", analysis.risk_level.upper()],
    ]
    meta_tbl = Table(meta_rows, colWidths=[34 * mm, 64 * mm, 38 * mm, 42 * mm])
    meta_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f1f5f9")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(meta_tbl)
    story.append(Spacer(1, 3))
    story.append(Paragraph(f"<b>SHA-256 Digest:</b> {escape(analysis.sha256_hash)}", mono_style))

    # Visual Evidence Grid
    evidence_candidates = [
        ("original", "Original / Keyframe"),
        ("annotated", "Face Annotations"),
        ("timeline", "Temporal Risk Timeline"),
        ("heatmap", analysis.saliency_method or "Saliency Heatmap"),
        ("ela", "Error Level Analysis (ELA)"),
        ("fft", "2D FFT Spectrum"),
        ("spectrogram", "Log-Mel Spectrogram"),
    ]
    loaded_imgs = []
    for key, label in evidence_candidates:
        if key in analysis.artifacts:
            fname = analysis.artifacts[key].rsplit("/", 1)[-1]
            try:
                p = artifact_path(analysis.id, fname)
                if p.exists():
                    loaded_imgs.append((p, label))
            except Exception:
                continue

    if loaded_imgs:
        story.append(Paragraph("Visual Forensic Artifacts", h2_style))
        cells = []
        row = []
        for p, label in loaded_imgs[:4]:
            img_obj = RLImage(str(p), width=82 * mm, height=52 * mm, kind="proportional")
            cell = Table(
                [[img_obj], [Paragraph(f"<b>{escape(label)}</b>", ParagraphStyle("Cap", fontSize=7.5, alignment=1, textColor=colors.HexColor("#475569")))]],
                colWidths=[86 * mm],
            )
            cell.setStyle(
                TableStyle(
                    [
                        ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            row.append(cell)
            if len(row) == 2:
                cells.append(row)
                row = []
        if row:
            row.append("")
            cells.append(row)
        grid = Table(cells, colWidths=[89 * mm, 89 * mm])
        grid.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        story.append(grid)

    # Model Ensemble Breakdown
    all_models = analysis.model_scores + analysis.audio_model_scores
    if all_models:
        story.append(Paragraph("Neural Ensemble Breakdown", h2_style))
        rows = [["Model", "Modality", "Weight", "Fake %", "Real %", "Label", "Latency"]]
        for m in all_models:
            rows.append(
                [
                    escape(m.display_name),
                    m.modality.upper(),
                    f"{m.weight:.2f}",
                    f"{m.fake_probability * 100:.1f}%" if not m.error else "ERR",
                    f"{m.real_probability * 100:.1f}%" if not m.error else "ERR",
                    escape(m.predicted_label),
                    f"{m.latency_ms} ms",
                ]
            )
        mt = Table(rows, colWidths=[64 * mm, 19 * mm, 16 * mm, 18 * mm, 18 * mm, 23 * mm, 20 * mm])
        mt.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(mt)

    # Key Findings
    if analysis.findings:
        story.append(Paragraph("Key Forensic Findings", h2_style))
        for f in analysis.findings:
            story.append(
                Paragraph(
                    f"• <b>[{escape(f.severity.upper())} / {escape(f.source)}] {escape(f.title)}</b> — {escape(f.detail)}",
                    ParagraphStyle("FI", parent=body_style, fontSize=8.3, spaceAfter=2.5),
                )
            )

    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "<b>Methodology & Limitations Disclaimer:</b> This report combines pretrained neural detectors "
            "(CommunityForensics ViT, SigLIP-512, ViT-v2, Swin-SDXL, Wav2Vec2) with classical image/audio "
            "forensic heuristics (ELA, 2D FFT spectrum, residual noise, metadata inspection). Automated deepfake "
            "detection is probabilistic and must NOT be treated as standalone legal, journalistic, or evidentiary proof. "
            "Heavy compression, resizing, lighting, or unseen generative models may affect scores.",
            ParagraphStyle("Disc", fontSize=7.5, leading=10.5, textColor=colors.HexColor("#64748b")),
        )
    )

    doc.build(story)
    return buf.getvalue()
