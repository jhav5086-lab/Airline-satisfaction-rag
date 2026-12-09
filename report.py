"""FILE 4 — report.py
Builds the PDF evaluation report (reportlab) from the same computed numbers/figures
as the dashboard, using the user's current model, positive class, threshold and costs.
"""
from __future__ import annotations
import io
from datetime import datetime
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image, PageBreak)
import analysis as A
import plots as P


def _img(fig, width_cm):
    png = P.to_png(fig)
    from PIL import Image as PIL
    w, h = PIL.open(io.BytesIO(png)).size
    return Image(io.BytesIO(png), width=width_cm * cm, height=width_cm * cm * h / w)


def _table(df: pd.DataFrame, col_widths=None, fmt=None):
    fmt = fmt or {}
    data = [list(df.columns)]
    for _, r in df.iterrows():
        data.append([fmt.get(c, lambda v: v)(r[c]) if c in fmt else (f"{r[c]:,.4f}" if isinstance(r[c], float) else str(r[c]))
                     for c in df.columns])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return t


def build_report(art: dict, scorers: dict, sel_key: str, thr: float,
                 cost_fp: float, cost_fn: float, positive: str) -> bytes:
    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Heading1"], textColor=colors.HexColor("#1e3a8a"), fontSize=16)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], textColor=colors.HexColor("#1e3a8a"), fontSize=12, spaceBefore=10)
    B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9, leading=12.5)
    SM = ParagraphStyle("SM", parent=B, fontSize=7.5, textColor=colors.grey)

    sc = scorers[sel_key]
    imb = A.imbalance_report(art["y"])
    m = sc.metrics(thr)
    opts = A.optimal_thresholds(sc, cost_fp, cost_fn)
    sweep = A.add_cost(sc.sweep(501), cost_fp, cost_fn)
    meta = art.get("meta", {})
    story = []

    story += [Paragraph("Airline Passenger Satisfaction — Logistic Regression Evaluation", H1),
              Paragraph(f"Generated {datetime.now():%Y-%m-%d %H:%M} · Model: <b>{sc.label}</b> · "
                        f"Positive class: <b>{sc.pos_name}</b> · Threshold: <b>{thr:.2f}</b> · "
                        f"Cost FP = {cost_fp:g}, Cost FN = {cost_fn:g}", B),
              Paragraph(f"{meta.get('model', 'Logistic regression')}. {meta.get('cv', '')}. "
                        "All metrics below are computed from out-of-fold predictions.", SM),
              Spacer(1, 6)]

    # 1 dataset
    story += [Paragraph("1. Dataset and class balance", H2),
              Paragraph(f"{imb['n']:,} training passengers: {imb['n_pos']:,} satisfied "
                        f"({imb['pos_rate']:.1%}) and {imb['n_neg']:,} not satisfied. Imbalance ratio "
                        f"{imb['ratio']:.2f}:1 → <b>{imb['severity']}</b>. "
                        f"<b>{imb['strategy']['headline']}</b>", B)]
    story += [Paragraph("• " + s, B) for s in imb["strategy"]["steps"]]
    story.append(_img(P.fig_class_balance(imb), 8))

    # 2 comparison
    story += [PageBreak(), Paragraph("2. Model comparison", H2)]
    rows = []
    for k, s_ in scorers.items():
        mm, sm_ = s_.metrics(thr), s_.summary()
        rows.append({"Model": s_.label, "ROC-AUC": sm_["roc_auc"], "PR-AUC": sm_["pr_auc"], "Brier": sm_["brier"],
                     "Precision": mm["precision"], "Recall": mm["recall"], "F1": mm["f1"], "Accuracy": mm["accuracy"]})
    story.append(_table(pd.DataFrame(rows), col_widths=[5.2 * cm] + [1.7 * cm] * 7))
    story.append(Paragraph(f"Precision / recall / F1 / accuracy are at threshold {thr:.2f}; AUCs and Brier are threshold-free.", SM))
    story.append(Table([[_img(P.fig_roc(scorers, thr, sel_key), 8.4), _img(P.fig_pr(scorers, thr, sel_key), 8.4)]]))

    # 3 selected model at threshold
    story += [PageBreak(), Paragraph(f"3. {sc.label} at threshold {thr:.2f}", H2)]
    mt = pd.DataFrame([{"Metric": k, "Value": v} for k, v in [
        ("Accuracy", m["accuracy"]), ("Precision", m["precision"]), ("Recall / sensitivity", m["recall"]),
        ("Specificity", m["specificity"]), ("F1", m["f1"]), ("Balanced accuracy", m["balanced_accuracy"]),
        ("MCC", m["mcc"]), ("False positive rate", m["fpr"]), ("False negative rate", m["fnr"])]])
    story.append(Table([[_table(mt, col_widths=[4.5 * cm, 2.5 * cm], fmt={"Value": lambda v: f"{v:.4f}"}),
                         _img(P.fig_confusion(m, sc.pos_name, sc.neg_name), 8)]]))
    story.append(Paragraph(A.guidance_text(sc, cost_fp, cost_fn).replace("**", "").replace("  \n", "<br/>"), B))
    story.append(Table([[_img(P.fig_hist(sc, thr), 8.4), _img(P.fig_calibration(sc), 7)]]))

    # 4 thresholds and cost
    story += [PageBreak(), Paragraph("4. Threshold choice and cost", H2),
              Paragraph(f"With cost_FP = {cost_fp:g} and cost_FN = {cost_fn:g}, total cost = "
                        f"{cost_fp:g}·FP + {cost_fn:g}·FN. The rule threshold ≈ cost_FP/(cost_FP+cost_FN) = "
                        f"{opts['theoretical_if_calibrated']:.2f} holds when probabilities are calibrated.", B)]
    tt = A.threshold_table(sc, opts, cost_fp, cost_fn)
    story.append(_table(tt, fmt={"FP": lambda v: f"{int(v):,}", "FN": lambda v: f"{int(v):,}",
                                 "total_cost": lambda v: f"{v:,.0f}", "threshold": lambda v: f"{v:.3f}"}))
    bc = A.baseline_costs(sc, cost_fp, cost_fn)
    story.append(Paragraph(f"Reference: flagging everyone costs {bc['flag_everyone_positive']:,.0f}; "
                           f"flagging nobody costs {bc['flag_nobody']:,.0f}.", SM))
    story.append(Table([[_img(P.fig_sweep(sweep, thr, opts), 8.4), _img(P.fig_cost(sweep, thr, opts['min_cost']), 8.4)]]))

    # 5 drivers
    if art.get("coef_B") is not None or art.get("shap") is not None:
        story += [PageBreak(), Paragraph("5. What drives the predictions", H2)]
        imgs = []
        if art.get("coef_B") is not None:
            cb = art["coef_B"].copy()
            if "abs_coef" not in cb: cb["abs_coef"] = cb["coef"].abs()
            imgs.append(_img(P.fig_coefs(cb, "Model B coefficients (interpretive)"), 8.4))
        if art.get("shap") is not None:
            imgs.append(_img(P.fig_shap(art["shap"]), 8.4))
        story.append(Table([imgs]))
        if art.get("segments") is not None:
            story.append(_img(P.fig_segments(art["segments"]), 10))

    story += [Spacer(1, 8), Paragraph("Caveats", H2),
              Paragraph("Coefficients and SHAP values are associations, not causal effects. Rating features are strongly "
                        "correlated (halo effect), so individual touchpoint effects cannot be separated cleanly. "
                        "The dataset appears synthetic; real-world performance may differ. Costs used here are "
                        "illustrative inputs, not measured financial figures.", B)]

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                      topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                      title="Airline satisfaction — evaluation report").build(story)
    return buf.getvalue()
