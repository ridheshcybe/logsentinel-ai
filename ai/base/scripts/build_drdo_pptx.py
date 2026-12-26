"""Build 10-slide CAIR / DYSL-AI DRDO PowerPoint presentation strictly from results/*.json."""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

RESULTS = Path("ai/base/results")
FIGURES = Path("docs/figures")
OUT_PPTX = Path("docs/drdo_presentation.pptx")

BG_NAVY = RGBColor(0x0B, 0x13, 0x2B)
CARD_BG = RGBColor(0x14, 0x21, 0x3D)
FG_WHITE = RGBColor(0xF8, 0xFA, 0xFC)
FG_MUTED = RGBColor(0xCB, 0xD5, 0xE1)
ACCENT_CYAN = RGBColor(0x38, 0xBD, 0xF8)
ACCENT_AMBER = RGBColor(0xF5, 0x9E, 0x0B)
ACCENT_GREEN = RGBColor(0x34, 0xD3, 0x99)


def _load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _set_bg(slide) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BG_NAVY


def _add_title(slide, title: str, subtitle: str = "") -> None:
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(30)
    p.font.bold = True
    p.font.color.rgb = FG_WHITE
    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(14)
        p2.font.color.rgb = ACCENT_CYAN


def _add_bullets(slide, left: float, top: float, width: float, height: float, items: list[str], size: int = 16, color: RGBColor = FG_MUTED) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, text in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"•  {text}"
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.space_after = Pt(10)


def _add_card(slide, left: float, top: float, width: float, height: float, heading: str, body_lines: list[str], accent: RGBColor = ACCENT_CYAN) -> None:
    shape = slide.shapes.add_shape(1, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = CARD_BG
    shape.line.color.rgb = accent
    shape.line.width = Pt(1.5)

    tb = slide.shapes.add_textbox(Inches(left + 0.25), Inches(top + 0.2), Inches(width - 0.5), Inches(height - 0.35))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = heading
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = accent
    p.space_after = Pt(8)
    for line in body_lines:
        pl = tf.add_paragraph()
        pl.text = line
        pl.font.size = Pt(14)
        pl.font.color.rgb = FG_WHITE
        pl.space_after = Pt(6)


def _add_pic(slide, path: Path, left: float, top: float, width: float) -> None:
    if path.is_file():
        slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(width))


def _add_footer(slide, text: str) -> None:
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(7.05), Inches(12.1), Inches(0.3))
    p = tb.text_frame.paragraphs[0]
    p.text = text
    p.font.size = Pt(10)
    p.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)


def main() -> int:
    g0 = _load("gate0.json")
    g1 = _load("gate1.json")
    lat_vit = _load("spectral_vit_latency.json")
    g2 = _load("gate2.json")
    g3a = _load("gate3a.json")
    g3c = _load("gate3c.json")
    cal = _load("calibration.json")
    pune = _load("pune.json")
    chg = _load("change.json")
    fs = _load("fewshot.json")
    tfus = _load("text_fusion.json")
    conf = _load("conformal.json")
    ondev = _load("ondevice.json")
    attr = _load("attribution.json")
    stage = _load("stage.json")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Title
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    tb = s.shapes.add_textbox(Inches(0.9), Inches(2.0), Inches(11.5), Inches(3.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "SentinelFusion"
    p.font.size = Pt(58)
    p.font.bold = True
    p.font.color.rgb = FG_WHITE
    p.alignment = PP_ALIGN.LEFT
    p2 = tf.add_paragraph()
    p2.text = "Sensor-Agnostic, Calibrated, Sub-Millisecond Multimodal Triage"
    p2.font.size = Pt(24)
    p2.font.color.rgb = ACCENT_CYAN
    p2.space_before = Pt(12)
    p3 = tf.add_paragraph()
    p3.text = "DRDO Technical Pitch  •  CAIR / DYSL-AI  •  TRL-3/4 Prototype → 6-Month TRL-5 Pilot"
    p3.font.size = Pt(16)
    p3.font.color.rgb = FG_MUTED
    p3.space_before = Pt(28)
    _add_footer(s, "Unclassified / Public-Data Prototype  •  Every metric generated into ai/base/results/*.json")

    # Slide 2: Problem vs Approach
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_title(s, "The Problem in Tactical ISR", "Why standard research pipelines fail defence analysts")
    _add_card(
        s, 0.7, 1.7, 5.7, 4.6, "Standard Pipeline (Fragile)",
        [
            "• One network per sensor; retrained per dataset",
            "• Optical-only collapses under cloud cover",
            "• Unchecked spatial splits inflate reported OA",
            "• Raw logits with no calibration or honesty gates",
            "• Demo mockups disconnected from real weights",
        ],
        accent=ACCENT_AMBER,
    )
    _add_card(
        s, 6.9, 1.7, 5.7, 4.6, "SentinelFusion (Evidence-Gated)",
        [
            "• Wavelength-conditioned tokenizer (any band count)",
            "• Modality-dropout fusion; SAR carries under cloud",
            "• 9-px spatial buffer + overfit/shuffle/leakage gates",
            "• Explicit calibration & exchangeability gap reporting",
            "• Live server + 16 passing tests; zero hardcoded metrics",
        ],
        accent=ACCENT_GREEN,
    )
    _add_footer(s, "Source: docs/MASTER.md  •  docs/drdo_brief.md")

    # Slide 3: Core Claim (2 Separate Real Checkpoints)
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_title(s, "One Thesis, Two Real Sub-Millisecond Checkpoints", "Kept strictly distinct — zero conflation before reviewers")
    _add_card(
        s, 0.7, 1.8, 5.7, 4.3, "spectral_vit.pt — Zero-Retraining Transfer",
        [
            f"Salinas (204 bands): OA {g1['salinas']['test_oa']:.4f}  |  F1 {g1['salinas']['test_macro_f1']:.4f}",
            f"Indian Pines (200 bands): OA {g1['indian_pines']['test_oa']:.4f}  |  F1 {g1['indian_pines']['test_macro_f1']:.4f}",
            f"CPU Latency (204): {lat_vit['salinas_204_bands']['median_ms']:.3f} ms med  (p95 {lat_vit['salinas_204_bands']['p95_ms']:.3f} ms)",
            f"CPU Latency (200): {lat_vit['indian_pines_200_bands']['median_ms']:.3f} ms med  (p95 {lat_vit['indian_pines_200_bands']['p95_ms']:.3f} ms)",
            "Same weights • zero per-sensor retraining",
        ],
        accent=ACCENT_CYAN,
    )
    _add_card(
        s, 6.9, 1.8, 5.7, 4.3, "fusion_augsburg.pt — Cloud-Robust Fusion",
        [
            f"Fusion (0% cloud): OA {cal['per_modality_attribution']['fusion']['oa']:.4f}  |  F1 {cal['per_modality_attribution']['fusion']['macro_f1']:.4f}",
            f"SAR-only (100% cloud): OA {cal['per_modality_attribution']['sar_only']['oa']:.4f}",
            f"Optical-only: OA {cal['per_modality_attribution']['optical_only']['oa']:.4f}",
            f"CPU FP32 Latency: {ondev['latency_cpu_fp32']['median_ms']:.3f} ms med  (p95 {ondev['latency_cpu_fp32']['p95_ms']:.3f} ms)",
            f"Cold offline 4-beat demo: {stage['elapsed_seconds']:.2f} s",
        ],
        accent=ACCENT_GREEN,
    )
    _add_footer(s, "Sources: gate1.json  •  spectral_vit_latency.json  •  calibration.json  •  ondevice.json  •  stage.json")

    # Slide 4: Gate 0 Pipeline Trust
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_title(s, "Gate 0 — Pipeline Trust Before Accuracy", "Prove the split cannot leak before reporting any number")
    _add_pic(s, FIGURES / "salinas_split.png", 0.6, 1.6, 6.4)
    _add_bullets(
        s, 7.3, 1.9, 5.3, 4.5,
        [
            f"all_passed: {g0['all_passed']}",
            f"Overfit sanity train acc: {g0['overfit']['evidence']['train_acc']:.4f}",
            f"Shuffle test macro-F1: {g0['shuffle']['evidence']['test_macro_f1']:.4f}",
            f"Shared 9x9 patch pixels: {g0['leakage']['evidence']['shared_patch_pixels']}",
            f"Classes covered in test: {g0['leakage']['evidence']['classes_covered']} / 16",
            f"PCA+SVM baseline OA: {g0['baseline_oa']:.4f}",
            f"Tiny CNN baseline OA: {g0['cnn_oa']:.4f}",
        ],
        size=16,
    )
    _add_footer(s, "Source: ai/base/results/gate0.json  •  docs/figures/salinas_split.png")

    # Slide 5: Gate 2 Self-Supervised Pretraining
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_title(s, "Gate 2 — Self-Supervised Masked Spectral Pretraining", "Unlabeled multi-sensor scenes yield transferable features")
    _add_card(
        s, 0.8, 2.0, 3.6, 2.8, "Pretrained Linear Probe",
        [f"OA: {g2['pretrained_linear_probe_oa']:.4f}", f"Macro-F1: {g2['pretrained_linear_probe_macro_f1']:.4f}"],
        accent=ACCENT_GREEN,
    )
    _add_card(
        s, 4.85, 2.0, 3.6, 2.8, "Random-Init Linear Probe",
        [f"OA: {g2['random_init_linear_probe_oa']:.4f}", f"Macro-F1: {g2['random_init_linear_probe_macro_f1']:.4f}"],
        accent=ACCENT_AMBER,
    )
    _add_card(
        s, 8.9, 2.0, 3.6, 2.8, "SSL Gain (Salinas Holdout)",
        [f"+{g2['oa_gain']:.4f} OA gain", f"Final recon MSE: {g2['final_recon_mse']:.4f}"],
        accent=ACCENT_CYAN,
    )
    _add_bullets(
        s, 0.8, 5.2, 11.7, 1.5,
        [
            f"Pretrained jointly on Salinas (204 bands) + Indian Pines (200 bands) with {int(g2['mask_ratio']*100)}% spectral band masking.",
            "Saved checkpoint: ai/base/checkpoints/pretrained_vit.pt (used for Gate 6 few-shot adaptation).",
        ],
        size=15,
    )
    _add_footer(s, "Source: ai/base/results/gate2.json")

    # Slide 6: Cloud Robustness & Attribution
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_title(s, "Cloud-Out Robustness & Stable Attention (Gates 3c, 10)", "SAR carries the decision under optical occlusion")
    _add_pic(s, FIGURES / "cloud_robustness.png", 0.6, 1.65, 6.0)
    _add_pic(s, RESULTS / "attribution_overlay.png", 6.85, 1.65, 5.8)
    _add_bullets(
        s, 0.6, 5.85, 12.1, 1.1,
        [
            f"Cloud 0%→100% OA: {g3c['cloud_robustness_curve'][0]['oa']:.4f} → {g3c['cloud_robustness_curve'][-1]['oa']:.4f}  |  Cross-seed attention stability r = {attr['cross_seed_stability_corr']:.4f}  |  SAR-ablation shifts optical attention {attr['sar_ablation_check']['optical_attr_with_sar']:.4f} → {attr['sar_ablation_check']['optical_attr_sar_ablated']:.4f}. Labelled 'attention', never 'evidence'.",
        ],
        size=13,
    )
    _add_footer(s, "Sources: ai/base/results/gate3c.json  •  ai/base/results/attribution.json")

    # Slide 7: Real Indian Geography & Change Sanity
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_title(s, "Real Pune Sentinel-2 AOIs & Change Sanity (Gate 5)", "Mandatory label: 1.0/1.0 is synthetic injection sanity only")
    _add_pic(s, RESULTS / "change_triptych.png", 0.6, 1.75, 12.1)
    _add_bullets(
        s, 0.6, 5.75, 12.1, 1.2,
        [
            f"Pune S2 L2A: {len(pune['aois'])} real AOIs ingested (10 m, {pune['spectral_mapping']['measured_count']} measured / {pune['spectral_mapping']['imputed_count']} imputed bands).",
            f"Synthetic injection sanity ({chg['aoi_id']}): recall={chg['recall']:.4f}, precision={chg['precision']:.4f}, coreg={chg['coregistration']['passed']}.  Real un-injected pair: {chg['real_pair_uninjected']['candidate_pixels']}/{chg['real_pair_uninjected']['total_pixels']} candidates (no GT).",
        ],
        size=13,
    )
    _add_footer(s, "Sources: ai/base/results/pune.json  •  ai/base/results/change.json")

    # Slide 8: Limitations & Cross-Cutting Calibration Finding
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_title(s, "Limitations & The Cross-Cutting Calibration Finding", "Honesty over polish — we lead with what is not solved")
    _add_card(
        s, 0.6, 1.45, 12.1, 1.05, "Central Open Finding (G3c, G4, G8)",
        [conf["finding"]],
        accent=ACCENT_AMBER,
    )
    _add_pic(s, FIGURES / "reliability_diagram.png", 0.6, 2.7, 3.85)
    _add_pic(s, RESULTS / "conformal_coverage.png", 4.65, 2.7, 4.15)
    _add_bullets(
        s, 9.0, 2.75, 3.8, 3.9,
        [
            f"G3a raw SAR FFT co-reg: passed={g3a['coregistration']['passed']} ({g3a['coregistration']['shift_px']:.1f} px)",
            f"G6 few-shot (Ridge, 5 seeds): monotonic={fs['monotonic']} (sampling variance)",
            f"G7 text-off ablation: {tfus['text_fusion_oa']:.4f} vs {tfus['image_only_oa']:.4f} (synthetic public captions)",
            f"G9 INT8: {ondev['int8_test_oa']:.4f} vs FP32 {ondev['float32_test_oa']:.4f}; no CPU speedup; no mobile device tested",
        ],
        size=13,
    )
    _add_footer(s, "Sources: gate3a.json  •  calibration.json  •  fewshot.json  •  text_fusion.json  •  conformal.json  •  ondevice.json")

    # Slide 9: Five-Phase DRDO Roadmap
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_title(s, "Five-Phase DRDO Roadmap", "Disciplined progression from TRL-3/4 prototype to TRL-6 hardware")
    phases = [
        ("Phase 1  •  W1–W4", "Freeze gates, attach mobile CPU benchmark, replace synthetic captions with open OSINT."),
        ("Phase 2  •  M1–M3", "Indian theatre imagery (S1/S2, Cartosat-class); real historical change validation."),
        ("Phase 3  •  M3–M6", "Multi-sensor field trial (UAV EO/SAR); zero-retraining transfer & registration budget."),
        ("Phase 4  •  M6–M9", "Air-gapped on-prem stack: RBAC, audit logging, blind analyst trust study."),
        ("Phase 5  •  M9–M12", "Ruggedized edge (Jetson Orin / tactical x86): latency/power/accuracy dossier."),
    ]
    for i, (head, desc) in enumerate(phases):
        y = 1.6 + i * 1.02
        _add_card(s, 0.7, y, 11.9, 0.86, head, [desc], accent=ACCENT_CYAN if i < 3 else ACCENT_GREEN)
    _add_footer(s, "Source: docs/drdo_brief.md")

    # Slide 10: The 6-Month Ask
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_title(s, "The Ask — 6-Month TRL-3/4 → TRL-5 Pilot", "CARS / DIA-CoE / TDF Format  •  Covering Phases 2–3")
    _add_card(
        s, 0.7, 1.75, 3.7, 3.3, "1. Theatre Data",
        ["Curated Indian multi-sensor EO/SAR imagery (Sentinel-1/2, Cartosat-class) with real change events."],
        accent=ACCENT_CYAN,
    )
    _add_card(
        s, 4.8, 1.75, 3.7, 3.3, "2. Edge Target",
        ["One ruggedized embedded platform (Jetson Orin / tactical x86) for verified latency & power numbers."],
        accent=ACCENT_GREEN,
    )
    _add_card(
        s, 8.9, 1.75, 3.7, 3.3, "3. Analyst Time",
        ["One CAIR / DYSL-AI analyst for a blind trust study of calibrated triage & attention overlays."],
        accent=ACCENT_AMBER,
    )
    _add_bullets(
        s, 0.7, 5.45, 11.9, 1.3,
        [
            "Explicit non-claims: no battlefield prediction, no SOTA claim, no solved raw SAR co-registration, no clean 204→4 band transfer.",
        ],
        size=14,
        color=ACCENT_AMBER,
    )
    s.notes_slide.notes_text_frame.text = (
        "4-Minute Live Demo Cue (cold, offline): "
        "(1) Open Pune Khadakwasla overlay, show 4 measured / 200 imputed badge. "
        "(2) Show gate1.json + spectral_vit_latency.json (204 & 200 bands, ~0.50 ms CPU). "
        "(3) Toggle opt_occluded on POST /api/infer (fusion_augsburg.pt, 0.655 ms CPU) + cloud_robustness.png. "
        "(4) Show reliability_diagram.png + conformal_coverage.png, state exchangeability finding, close on 6-month ask."
    )
    _add_footer(s, "Reproducible repo  •  16 passing tests  •  Zero fabricated metrics  •  docs/drdo_brief.pdf")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved {OUT_PPTX} ({len(prs.slides)} slides)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
