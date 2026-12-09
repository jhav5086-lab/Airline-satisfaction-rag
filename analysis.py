"""FILE 2 — analysis.py
Pure computation (no Streamlit, no LLM). Everything the app, the PDF and the
chat report is computed here from the notebook's saved out-of-fold predictions.
"""
from __future__ import annotations
import json, os
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, roc_curve, precision_recall_curve,
                             average_precision_score, brier_score_loss)

MODEL_LABELS = {
    "A": "Model A — predictive",
    "B": "Model B — interpretive",
    "A_balanced": "Model A — class_weight='balanced'",
}
PRED_KEYS = {"A": "oof_A", "B": "oof_B", "A_balanced": "oof_A_balanced"}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_artifacts(art_dir: str = "artifacts") -> dict:
    pred_path = os.path.join(art_dir, "predictions.npz")
    if not os.path.exists(pred_path):
        raise FileNotFoundError(
            f"'{pred_path}' not found. Run the export cell (file 1) at the end of the "
            f"notebook, then place the 'artifacts' folder next to app.py.")
    z = np.load(pred_path)
    y = z["y"].astype(int)
    preds = {k: z[PRED_KEYS[k]].astype(float) for k in PRED_KEYS if PRED_KEYS[k] in z.files}

    def _csv(name):
        p = os.path.join(art_dir, name)
        return pd.read_csv(p) if os.path.exists(p) else None

    meta_p = os.path.join(art_dir, "meta.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    return {"y": y, "preds": preds, "meta": meta,
            "coef_A": _csv("coefficients_A.csv"), "coef_B": _csv("coefficients_B.csv"),
            "shap": _csv("shap_importance.csv"), "segments": _csv("segments.csv")}


# --------------------------------------------------------------------------- #
# Class imbalance
# --------------------------------------------------------------------------- #
def imbalance_report(y) -> dict:
    y = np.asarray(y).astype(int)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    maj, mini = max(n0, n1), max(1, min(n0, n1))
    ratio = maj / mini
    if ratio < 1.5:
        sev = "Balanced / mild imbalance"
        strat = {
            "headline": "No resampling needed.",
            "steps": ["Keep stratified CV (already done).",
                      "Report ROC-AUC and PR-AUC; choose the decision threshold from your FP/FN costs, not the default 0.5.",
                      "class_weight='balanced' is optional and mostly just shifts the best threshold."],
        }
    elif ratio < 4:
        sev = "Moderate imbalance"
        strat = {
            "headline": "Use class weights and tune the threshold.",
            "steps": ["class_weight='balanced' in LogisticRegression.",
                      "Judge with PR-AUC, recall, precision, F1 — accuracy alone is misleading.",
                      "Tune the threshold on out-of-fold predictions using your costs."],
        }
    elif ratio < 10:
        sev = "Strong imbalance"
        strat = {
            "headline": "Weights + PR-based metrics + threshold tuning; consider resampling.",
            "steps": ["class_weight='balanced'.",
                      "PR-AUC / recall-at-precision as the main metric.",
                      "Optionally SMOTE or undersampling — only inside each CV training fold, never before splitting.",
                      "Tune the threshold from costs."],
        }
    else:
        sev = "Severe imbalance"
        strat = {
            "headline": "Treat as rare-event problem.",
            "steps": ["class_weight='balanced' plus resampling inside CV folds.",
                      "Use PR-AUC, recall at fixed precision, cost-based thresholds.",
                      "Consider anomaly-detection or more data for the minority class."],
        }
    return {"n": int(len(y)), "n_pos": n1, "n_neg": n0, "pos_rate": n1 / len(y),
            "ratio": ratio, "severity": sev, "strategy": strat}


# --------------------------------------------------------------------------- #
# Scorer: fast metrics at any threshold
# --------------------------------------------------------------------------- #
def _from_counts(tp, fp, tn, fn) -> dict:
    tp, fp, tn, fn = [np.asarray(v, dtype=float) for v in (tp, fp, tn, fn)]

    def div(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(b > 0, a / np.where(b > 0, b, 1), 0.0)
    total = tp + fp + tn + fn
    prec, rec, spec = div(tp, tp + fp), div(tp, tp + fn), div(tn, tn + fp)
    f1 = div(2 * prec * rec, prec + rec)
    mcc_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "accuracy": div(tp + tn, total), "precision": prec, "recall": rec,
            "specificity": spec, "f1": f1, "balanced_accuracy": (rec + spec) / 2,
            "mcc": div(tp * tn - fp * fn, mcc_den),
            "fpr": 1 - spec, "fnr": 1 - rec, "predicted_positive_rate": div(tp + fp, total)}


class Scorer:
    """Wraps (y_true, probability). 'positive' decides which class is 'positive'."""

    def __init__(self, y, p, pos_name="satisfied", neg_name="not satisfied", label=""):
        self.y = np.asarray(y).astype(int)
        self.p = np.asarray(p, dtype=float)
        self.pos_name, self.neg_name, self.label = pos_name, neg_name, label
        order = np.argsort(self.p, kind="mergesort")
        self._ps = self.p[order]
        ys = self.y[order]
        self._cum_pos = np.concatenate([[0], np.cumsum(ys)])
        self._cum_neg = np.concatenate([[0], np.cumsum(1 - ys)])
        self.P = int(self.y.sum())
        self.N = int(len(self.y) - self.P)
        self._curves = {}

    # confusion counts for prediction rule  p >= thr  -> positive
    def counts(self, thr):
        thr = np.atleast_1d(np.asarray(thr, dtype=float))
        idx = np.searchsorted(self._ps, thr, side="left")
        tn, fn = self._cum_neg[idx], self._cum_pos[idx]
        return self.P - fn, self.N - tn, tn, fn          # tp, fp, tn, fn

    def metrics(self, thr: float) -> dict:
        tp, fp, tn, fn = self.counts(thr)
        out = {k: float(v[0]) for k, v in _from_counts(tp, fp, tn, fn).items()}
        for k in ("tp", "fp", "tn", "fn"):
            out[k] = int(out[k])
        out["threshold"] = float(thr)
        return out

    def sweep(self, n: int = 501) -> pd.DataFrame:
        thr = np.linspace(0.0, 1.0, n)
        tp, fp, tn, fn = self.counts(thr)
        d = _from_counts(tp, fp, tn, fn)
        return pd.DataFrame({"threshold": thr, **d})

    def summary(self) -> dict:
        if "summary" not in self._curves:
            self._curves["summary"] = {
                "roc_auc": float(roc_auc_score(self.y, self.p)),
                "pr_auc": float(average_precision_score(self.y, self.p)),
                "brier": float(brier_score_loss(self.y, self.p)),
                "prevalence": self.P / len(self.y)}
        return self._curves["summary"]

    def roc(self, max_pts: int = 2000):
        if "roc" not in self._curves:
            fpr, tpr, _ = roc_curve(self.y, self.p)
            self._curves["roc"] = _thin(fpr, tpr, max_pts)
        return self._curves["roc"]

    def pr(self, max_pts: int = 2000):
        if "pr" not in self._curves:
            pr, rc, _ = precision_recall_curve(self.y, self.p)
            self._curves["pr"] = _thin(rc, pr, max_pts)
        return self._curves["pr"]

    def calibration(self, bins: int = 10) -> pd.DataFrame:
        edges = np.linspace(0, 1, bins + 1)
        b = np.clip(np.digitize(self.p, edges[1:-1]), 0, bins - 1)
        df = pd.DataFrame({"b": b, "p": self.p, "y": self.y}).groupby("b").agg(
            mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index(drop=True)
        return df


def _thin(a, b, k):
    if len(a) <= k:
        return a, b
    idx = np.unique(np.linspace(0, len(a) - 1, k).astype(int))
    return a[idx], b[idx]


def make_scorer(art: dict, model_key: str, positive: str = "satisfied") -> Scorer:
    y, p = art["y"], art["preds"][model_key]
    label = MODEL_LABELS.get(model_key, model_key)
    if positive == "satisfied":
        return Scorer(y, p, "satisfied", "not satisfied", label)
    return Scorer(1 - y, 1 - p, "dissatisfied", "satisfied", label)


# --------------------------------------------------------------------------- #
# Cost-based thresholds
# --------------------------------------------------------------------------- #
def add_cost(sweep: pd.DataFrame, cost_fp: float, cost_fn: float) -> pd.DataFrame:
    s = sweep.copy()
    s["total_cost"] = cost_fp * s["fp"] + cost_fn * s["fn"]
    s["cost_per_passenger"] = s["total_cost"] / (s["tp"] + s["fp"] + s["tn"] + s["fn"])
    return s


def optimal_thresholds(sc: Scorer, cost_fp: float, cost_fn: float) -> dict:
    s = add_cost(sc.sweep(1001), cost_fp, cost_fn)
    youden = s["recall"] + s["specificity"] - 1
    theo = cost_fp / (cost_fp + cost_fn) if (cost_fp + cost_fn) > 0 else 0.5
    return {
        "default_0.5": 0.5,
        "min_cost": float(s.loc[s["total_cost"].idxmin(), "threshold"]),
        "max_f1": float(s.loc[s["f1"].idxmax(), "threshold"]),
        "youden_j": float(s.loc[youden.idxmax(), "threshold"]),
        "theoretical_if_calibrated": float(theo),
    }


def threshold_table(sc: Scorer, thresholds: dict, cost_fp: float, cost_fn: float) -> pd.DataFrame:
    rows = []
    for name, t in thresholds.items():
        m = sc.metrics(t)
        rows.append({"rule": name, "threshold": round(t, 3), "precision": m["precision"],
                     "recall": m["recall"], "specificity": m["specificity"], "f1": m["f1"],
                     "accuracy": m["accuracy"], "FP": m["fp"], "FN": m["fn"],
                     "total_cost": cost_fp * m["fp"] + cost_fn * m["fn"]})
    return pd.DataFrame(rows)


def baseline_costs(sc: Scorer, cost_fp: float, cost_fn: float) -> dict:
    return {"flag_everyone_positive": cost_fp * sc.N,      # all negatives become FP
            "flag_nobody": cost_fn * sc.P}                  # all positives become FN


def guidance_text(sc: Scorer, cost_fp: float, cost_fn: float) -> str:
    pos, neg = sc.pos_name, sc.neg_name
    fp_def = f"FP = predicted **{pos}** but the passenger is actually **{neg}**"
    fn_def = f"FN = predicted **{neg}** but the passenger is actually **{pos}**"
    if abs(cost_fp - cost_fn) < 1e-9:
        rule = ("FP and FN cost the same, so balance them: look at **F1 / balanced accuracy** "
                "and a threshold near 0.5 (for a calibrated model).")
    elif cost_fp > cost_fn:
        rule = (f"A false positive costs {cost_fp / cost_fn:.1f}× more than a false negative → "
                "focus on **precision** (and specificity). Raise the threshold; accept lower recall.")
    else:
        rule = (f"A false negative costs {cost_fn / cost_fp:.1f}× more than a false positive → "
                "focus on **recall / sensitivity**. Lower the threshold; accept lower precision.")
    return f"{fp_def}.  \n{fn_def}.  \n{rule}"
