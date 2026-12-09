"""FILE 3 — plots.py
Matplotlib figures shared by the dashboard, the PDF report and the chat.
Every figure is drawn from real computed data (never from LLM output).
"""
from __future__ import annotations
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = {"blue": "#2563eb", "orange": "#f97316", "green": "#16a34a", "red": "#dc2626",
     "gray": "#6b7280", "purple": "#7c3aed"}
SERIES = [C["blue"], C["orange"], C["green"], C["purple"]]


def _style(ax, title="", xl="", yl=""):
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_class_balance(imb: dict, pos_name="satisfied", neg_name="not satisfied"):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    vals = [imb["n_neg"], imb["n_pos"]]
    bars = ax.bar([f"{neg_name} (0)", f"{pos_name} (1)"], vals, color=[C["gray"], C["blue"]])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n{v / imb['n']:.1%}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(vals) * 1.22)
    _style(ax, f"Target balance — ratio {imb['ratio']:.2f}:1", "", "Passengers")
    fig.tight_layout(); return fig


def fig_roc(scorers: dict, thr=None, highlight=None):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for i, (k, sc) in enumerate(scorers.items()):
        x, y = sc.roc()
        ax.plot(x, y, color=SERIES[i % 4], lw=2.4 if k == highlight else 1.4,
                label=f"{sc.label} (AUC {sc.summary()['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], "--", color=C["gray"], lw=1, label="Random (AUC 0.5)")
    if thr is not None and highlight in scorers:
        m = scorers[highlight].metrics(thr)
        ax.scatter([m["fpr"]], [m["recall"]], s=70, color=C["red"], zorder=5, label=f"threshold {thr:.2f}")
    _style(ax, "ROC curve", "False positive rate (1 − specificity)", "True positive rate (recall)")
    ax.legend(fontsize=7, loc="lower right"); fig.tight_layout(); return fig


def fig_pr(scorers: dict, thr=None, highlight=None):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    prev = None
    for i, (k, sc) in enumerate(scorers.items()):
        x, y = sc.pr()
        prev = sc.summary()["prevalence"]
        ax.plot(x, y, color=SERIES[i % 4], lw=2.4 if k == highlight else 1.4,
                label=f"{sc.label} (AP {sc.summary()['pr_auc']:.4f})")
    if prev is not None:
        ax.axhline(prev, ls="--", color=C["gray"], lw=1, label=f"No-skill (= prevalence {prev:.2f})")
    if thr is not None and highlight in scorers:
        m = scorers[highlight].metrics(thr)
        ax.scatter([m["recall"]], [m["precision"]], s=70, color=C["red"], zorder=5, label=f"threshold {thr:.2f}")
    ax.set_ylim(0, 1.02)
    _style(ax, "Precision–Recall curve", "Recall", "Precision")
    ax.legend(fontsize=7, loc="lower left"); fig.tight_layout(); return fig


def fig_confusion(m: dict, pos_name, neg_name):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], dtype=float)
    rowpct = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.imshow(rowpct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            tag = [["TN", "FP"], ["FN", "TP"]][i][j]
            ax.text(j, i, f"{tag}\n{int(cm[i, j]):,}\n({rowpct[i, j]:.1%} of row)", ha="center", va="center",
                    color="white" if rowpct[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks([0, 1], [f"Pred {neg_name}", f"Pred {pos_name}"], fontsize=8)
    ax.set_yticks([0, 1], [f"Actual {neg_name}", f"Actual {pos_name}"], fontsize=8)
    ax.set_title(f"Confusion matrix @ threshold {m['threshold']:.2f}", fontsize=11, fontweight="bold")
    fig.tight_layout(); return fig


def fig_sweep(sweep, thr=None, marks: dict | None = None):
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for col, color in (("precision", C["blue"]), ("recall", C["orange"]), ("f1", C["green"]),
                       ("specificity", C["purple"])):
        ax.plot(sweep["threshold"], sweep[col], label=col, color=color, lw=1.8)
    if thr is not None:
        ax.axvline(thr, color=C["red"], lw=1.5, label=f"selected {thr:.2f}")
    for name, t in (marks or {}).items():
        ax.axvline(t, color=C["gray"], ls=":", lw=1)
    ax.set_ylim(0, 1.02)
    _style(ax, "Metrics vs decision threshold", "Threshold", "Score")
    ax.legend(fontsize=8); fig.tight_layout(); return fig


def fig_cost(sweep_cost, thr=None, best=None):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(sweep_cost["threshold"], sweep_cost["total_cost"], color=C["red"], lw=2)
    if thr is not None:
        ax.axvline(thr, color=C["blue"], lw=1.5, label=f"selected {thr:.2f}")
    if best is not None:
        row = sweep_cost.iloc[(sweep_cost["threshold"] - best).abs().argmin()]
        ax.scatter([row["threshold"]], [row["total_cost"]], color=C["green"], s=70, zorder=5,
                   label=f"min cost @ {best:.2f}")
    _style(ax, "Total cost vs threshold", "Threshold", "Total cost (FP·cost_FP + FN·cost_FN)")
    ax.legend(fontsize=8); fig.tight_layout(); return fig


def fig_hist(sc, thr=None):
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    bins = np.linspace(0, 1, 41)
    ax.hist(sc.p[sc.y == 0], bins=bins, alpha=0.6, color=C["gray"], label=f"actual {sc.neg_name}")
    ax.hist(sc.p[sc.y == 1], bins=bins, alpha=0.6, color=C["blue"], label=f"actual {sc.pos_name}")
    if thr is not None:
        ax.axvline(thr, color=C["red"], lw=1.5, label=f"threshold {thr:.2f}")
    _style(ax, f"Predicted P({sc.pos_name}) by actual class", "Predicted probability", "Passengers")
    ax.legend(fontsize=8); fig.tight_layout(); return fig


def fig_calibration(sc):
    d = sc.calibration()
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.plot([0, 1], [0, 1], "--", color=C["gray"], label="Perfect")
    ax.plot(d["mean_pred"], d["observed"], "o-", color=C["blue"], label=sc.label)
    _style(ax, f"Calibration (Brier {sc.summary()['brier']:.4f})", "Mean predicted probability", "Observed rate")
    ax.legend(fontsize=7); fig.tight_layout(); return fig


def fig_coefs(df, title, n=12):
    d = df.sort_values("abs_coef", ascending=False).head(n).iloc[::-1] if "abs_coef" in df else df.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.barh(d["feature"], d["coef"], color=[C["blue"] if v >= 0 else C["red"] for v in d["coef"]])
    ax.axvline(0, color="black", lw=0.8)
    _style(ax, title, "Coefficient (log-odds per +1 SD)", "")
    ax.tick_params(axis="y", labelsize=8); fig.tight_layout(); return fig


def fig_shap(df, n=12):
    col = "mean_abs_shap" if "mean_abs_shap" in df.columns else df.columns[1]
    d = df.sort_values(col, ascending=False).head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.barh(d["feature"], d[col], color=C["purple"])
    _style(ax, "Top drivers — mean |SHAP| (Model A)", "mean |SHAP|", "")
    ax.tick_params(axis="y", labelsize=8); fig.tight_layout(); return fig


def fig_segments(seg):
    fig, ax = plt.subplots(figsize=(6.2, 4))
    s = seg.copy(); s["name"] = s["segment_col"] + ": " + s["segment"]
    s = s.sort_values("satisfied_rate")
    ax.barh(s["name"], s["satisfied_rate"], color=C["blue"])
    ax.axvline(s["satisfied_rate"].mean(), color=C["gray"], ls="--", lw=1)
    ax.set_xlim(0, 1)
    _style(ax, "Satisfied rate by segment", "Share satisfied", "")
    ax.tick_params(axis="y", labelsize=8); fig.tight_layout(); return fig


def to_png(fig, dpi=150) -> bytes:
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight"); plt.close(fig)
    return buf.getvalue()
