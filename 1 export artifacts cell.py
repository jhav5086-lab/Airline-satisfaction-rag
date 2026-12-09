# =============================================================================
# FILE 1 — NOTEBOOK EXPORT CELL
# Paste as a NEW CELL at the very END of your notebook and run it once.
# It writes ./artifacts/ (small files) that the Streamlit app reads.
# The notebook stays the place where ALL analysis happens; the app never
# retrains anything, it only evaluates these saved predictions.
# Needs variables your notebook already has: y, oof_A, oof_B, X_A, X_B,
# final_A, final_B  (optional: coef_B, global_imp, train_raw, X_A_scaled,
# auc_A, ci_A_lo, ci_A_hi, auc_B, brier_A, ap_A)
# =============================================================================
import os, json
import numpy as np, pandas as pd
from datetime import datetime

_required = ["y", "oof_A", "oof_B", "X_A", "X_B", "final_A", "final_B"]
_missing = [n for n in _required if n not in globals()]
if _missing:
    raise NameError(f"Run the main notebook cell first — these variables are missing: {_missing}. "
                    "If your notebook uses different names, rename them at the top of this cell.")

ART_DIR = "artifacts"
RUN_BALANCED_COMPARISON = True      # also trains class_weight='balanced' (Model A) for comparison
os.makedirs(ART_DIR, exist_ok=True)

def _g(name, default=None):
    return globals().get(name, default)

def _f(v):
    try:
        return None if v is None else float(v)
    except Exception:
        return None

y_arr = np.asarray(y).astype(int)

# ---- 1. out-of-fold predictions (what every curve / matrix is computed from) ----
preds = {"y": y_arr,
         "oof_A": np.asarray(oof_A, dtype=np.float32),
         "oof_B": np.asarray(oof_B, dtype=np.float32)}

if RUN_BALANCED_COMPARISON and _g("X_A_scaled") is not None:
    from sklearn.model_selection import StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    skf_b = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_Ab = np.zeros(len(y_arr))
    for tr, va in skf_b.split(X_A_scaled, y_arr):
        m = LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000,
                               class_weight="balanced", random_state=42)
        m.fit(X_A_scaled[tr], y_arr[tr])
        oof_Ab[va] = m.predict_proba(X_A_scaled[va])[:, 1]
    preds["oof_A_balanced"] = oof_Ab.astype(np.float32)
    print("[export] class_weight='balanced' comparison model done")

np.savez_compressed(f"{ART_DIR}/predictions.npz", **preds)

# ---- 2. coefficients (features are standardised -> effect per +1 SD) ----
def _coef_table(model, cols):
    c = model.coef_[0]
    return pd.DataFrame({"feature": list(cols), "coef": c, "odds_ratio": np.exp(c)}) \
             .assign(abs_coef=lambda d: d["coef"].abs()).sort_values("abs_coef", ascending=False)

_coef_table(final_A, X_A.columns).to_csv(f"{ART_DIR}/coefficients_A.csv", index=False)
cB = _g("coef_B")
if cB is not None:
    cB = cB[cB["feature"] != "const"]
    cB.to_csv(f"{ART_DIR}/coefficients_B.csv", index=False)      # has std_err, p_value, CI
else:
    _coef_table(final_B, X_B.columns).to_csv(f"{ART_DIR}/coefficients_B.csv", index=False)

# ---- 3. SHAP importance (if computed) ----
gi = _g("global_imp")
if gi is not None:
    gi.to_csv(f"{ART_DIR}/shap_importance.csv", index=False)

# ---- 4. segment satisfaction rates (EDA) ----
tr_raw = _g("train_raw")
if tr_raw is not None and len(tr_raw) == len(y_arr):
    rows = []
    for col in ["Customer Type", "Type of Travel", "Class", "Gender"]:
        if col in tr_raw.columns:
            g = pd.DataFrame({"seg": tr_raw[col].astype(str).values, "y": y_arr}) \
                  .groupby("seg")["y"].agg(["mean", "count"]).reset_index()
            for _, r in g.iterrows():
                rows.append({"segment_col": col, "segment": r["seg"],
                             "satisfied_rate": float(r["mean"]), "n": int(r["count"])})
    pd.DataFrame(rows).to_csv(f"{ART_DIR}/segments.csv", index=False)

# ---- 5. metadata ----
meta = {
    "created": datetime.now().isoformat(timespec="seconds"),
    "n_train": int(len(y_arr)),
    "n_features_A": int(len(X_A.columns)), "n_features_B": int(len(X_B.columns)),
    "model": "LogisticRegression(penalty=l2, C=1.0, solver=lbfgs), features standardised",
    "cv": "5-fold stratified, seed 42 (all predictions are out-of-fold)",
    "positive_label": "satisfied (1)", "negative_label": "neutral or dissatisfied (0)",
    "notebook_metrics": {
        "auc_A": _f(_g("auc_A")), "auc_A_ci": [_f(_g("ci_A_lo")), _f(_g("ci_A_hi"))],
        "auc_B": _f(_g("auc_B")), "brier_A": _f(_g("brier_A")), "ap_A": _f(_g("ap_A")),
    },
    "feature_names_A": list(X_A.columns), "feature_names_B": list(X_B.columns),
}
json.dump(meta, open(f"{ART_DIR}/meta.json", "w"), indent=2)

print("[export] wrote:", sorted(os.listdir(ART_DIR)))
print("[export] now zip/commit the 'artifacts' folder next to app.py")
