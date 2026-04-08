"""
compile_report.py
=================
Run this script AFTER steg_eval.py has generated all plots.
Compiles all PNGs from the eval output folder into a single PDF.

Usage:
    python compile_report.py --out_dir ./eval_output_april_07
    python compile_report.py  # uses default ./eval_output
"""

import argparse
import os
from PIL import Image as PILImage
from reportlab.lib.pagesizes import A4, landscape
from reportlab.platypus import (SimpleDocTemplate, Image as RLImage,
                                 Paragraph, Spacer, PageBreak)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors


# ── Section order and labels ──────────────────────────────────────────────────
SECTIONS = [
    ("00_frequency_basis",    "Section 0 — Frequency Analysis Foundation",
     "Establishes what LF and HF mean in radial FFT space. "
     "Shows the 16 band structure, natural image power law, and justifies the LF/HF split."),

    ("01_lensless_analysis",  "Section 1 — Lensless Conversion Analysis",
     "Shows what the PSF does to the secret image before any steganography. "
     "MTF curve defines f_split. Energy loss per band. Baseline PSNR from direct reconstruction."),

    ("02_cover_container",    "Section 2 — Cover / Container Pair",
     "Shows Hnet embedding is spectrally invisible. "
     "3 bars per band: Cover (reference), Container, Delta (Container - Cover)."),

    ("03_secret_restoration", "Section 3 — Secret Restoration",
     "Shows how well Rnet recovers the lensless signal. "
     "3 bars per band: Secret Lensless, Partial Reconstruction, Delta. "
     "PSNR of both recovery paths vs original secret."),

    ("04_detectability",      "Section 4 — Detectability Analysis",
     "SRM blind steganalysis, FFT radial energy comparison, ROC curve, RS analysis. "
     "AUC near 0.5 = undetectable."),

    ("05_system_performance", "Section 5 — System Performance Summary",
     "Q1: Cover/Container PSNR and SSIM (invisibility). "
     "Q2: Secret recovery PSNR vs theoretical upper bound (direct reconstruction). "
     "Gap = cost of steganographic channel."),
]


def compile_pdf(out_dir: str):
    pdf_path = os.path.join(out_dir, "eval_report.pdf")

    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=landscape(A4),
        leftMargin=1.5*cm, rightMargin=1.5*cm,
        topMargin=1.5*cm,  bottomMargin=1.5*cm,
    )

    styles = getSampleStyleSheet()

    style_cover_title = ParagraphStyle(
        "CoverTitle", parent=styles["Title"],
        fontSize=24, spaceAfter=14,
        textColor=colors.HexColor("#0072B2"),
    )
    style_section = ParagraphStyle(
        "SectionTitle", parent=styles["Heading1"],
        fontSize=13, spaceBefore=4, spaceAfter=6,
        textColor=colors.HexColor("#0072B2"),
    )
    style_desc = ParagraphStyle(
        "Desc", parent=styles["Normal"],
        fontSize=8.5, spaceAfter=10,
        textColor=colors.HexColor("#444444"),
        leading=12,
    )
    style_caption = ParagraphStyle(
        "Caption", parent=styles["Normal"],
        fontSize=7, spaceAfter=4,
        textColor=colors.grey,
    )
    style_bullet = ParagraphStyle(
        "Bullet", parent=styles["Normal"],
        fontSize=10, spaceAfter=4, leftIndent=12,
    )

    page_w = landscape(A4)[0] - 3*cm
    page_h = landscape(A4)[1] - 4*cm

    story = []

    # ── Cover page ────────────────────────────────────────────────────────
    story.append(Spacer(1, 2.5*cm))
    story.append(Paragraph(
        "Lensless Steganography — Evaluation Report",
        style_cover_title))
    story.append(Paragraph(
        "Frequency-domain analysis of the steganographic pipeline.",
        styles["Normal"]))
    story.append(Spacer(1, 0.5*cm))

    for _, label, desc in SECTIONS:
        story.append(Paragraph(f"<b>{label}</b>", style_bullet))
        story.append(Paragraph(desc, style_desc))

    story.append(PageBreak())

    # ── One section per page group ────────────────────────────────────────
    for subdir_name, label, desc in SECTIONS:
        subdir_path = os.path.join(out_dir, subdir_name)
        if not os.path.isdir(subdir_path):
            print(f"  [skip] {subdir_name} — not found, run steg_eval.py first")
            continue

        pngs = sorted([f for f in os.listdir(subdir_path) if f.endswith(".png")])
        if not pngs:
            print(f"  [skip] {subdir_name} — no PNGs found")
            continue

        print(f"  Adding {label} ({len(pngs)} plots)...")

        # Section heading + description on first plot's page
        story.append(Paragraph(label, style_section))
        story.append(Paragraph(desc,  style_desc))

        for png in pngs:
            png_path = os.path.join(subdir_path, png)
            try:
                with PILImage.open(png_path) as im:
                    iw, ih = im.size

                # scale to fit page width
                scale = page_w / iw
                img_h = ih * scale
                # if too tall, scale down
                if img_h > page_h:
                    scale = page_h / ih
                    img_h = page_h
                img_w = iw * scale

                story.append(RLImage(png_path, width=img_w, height=img_h))
                # clean caption from filename
                caption = png.replace(".png", "").replace("_", " ").title()
                story.append(Paragraph(caption, style_caption))
                story.append(Spacer(1, 0.2*cm))

            except Exception as e:
                print(f"    [warn] {png}: {e}")

        story.append(PageBreak())

    doc.build(story)
    print(f"\n[OK] PDF saved: {pdf_path}")
    return pdf_path


def main():
    p = argparse.ArgumentParser(description="Compile steg_eval plots into PDF")
    p.add_argument("--out_dir", default="./eval_output_April_08",
                   help="Output directory from steg_eval.py")
    opt = p.parse_args()

    if not os.path.isdir(opt.out_dir):
        print(f"[ERROR] Directory not found: {opt.out_dir}")
        print("        Run steg_eval.py first to generate the plots.")
        return

    print(f"Compiling PDF from: {opt.out_dir}")
    compile_pdf(opt.out_dir)


if __name__ == "__main__":
    main()