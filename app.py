"""FILE 6 — app.py   (run:  streamlit run app.py)
Dashboard + PDF report + chat. All analysis comes from ./artifacts written by the notebook.
"""
import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import analysis as A
import plots as P
import report as R
import chat as C

st.set_page_config(page_title="Airline Satisfaction — Logistic Regression Evaluation", page_icon="🛫", layout="wide")
ART_DIR = C.secret("ARTIFACT_DIR", "artifacts")


def show(fig):
    st.pyplot(fig, width="stretch")
    plt.close(fig)


# ----------------------------------------------------------------------------- load
pred_file = os.path.join(ART_DIR, "predictions.npz")
if not os.path.exists(pred_file):
    st.error(f"`{pred_file}` not found. Run the export cell (file 1) at the end of your notebook and put the "
             "`artifacts/` folder next to `app.py`.")
    st.stop()
MTIME = os.path.getmtime(pred_file)


@st.cache_resource(show_spinner="Loading artifacts…")
def load(art_dir, mtime):
    return A.load_artifacts(art_dir)


@st.cache_resource(show_spinner=False)
def scorer(art_dir, mtime, key, positive):
    return A.make_scorer(load(art_dir, mtime), key, positive)


@st.cache_resource(show_spinner=False)
def retriever(art_dir, mtime):
    return C.Retriever(C.build_chunks(load(art_dir, mtime)))


@st.cache_resource(show_spinner=False)
def llm():
    return C.get_client_and_model()


art = load(ART_DIR, MTIME)
keys = list(art["preds"].keys())

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Analysis settings")
    sel = st.selectbox("Model", keys, format_func=lambda k: A.MODEL_LABELS[k])
    positive = st.radio("Positive class", ["satisfied", "dissatisfied"], horizontal=True,
                        help="Which outcome counts as 'positive' for precision/recall/FP/FN. "
                             "Pick the one you want to catch.")
    st.caption("FP = predicted positive, actually negative · FN = predicted negative, actually positive")
    cost_fp = st.number_input("Cost of a false positive", min_value=0.0, value=1.0, step=1.0)
    cost_fn = st.number_input("Cost of a false negative", min_value=0.0, value=1.0, step=1.0)
    if cost_fp + cost_fn == 0:
        cost_fp = cost_fn = 1.0

    sc = scorer(ART_DIR, MTIME, sel, positive)
    scs = {k: scorer(ART_DIR, MTIME, k, positive) for k in keys}
    opts = A.optimal_thresholds(sc, cost_fp, cost_fn)

    if "thr" not in st.session_state:
        st.session_state.thr = 0.5

    def _set(v):
        st.session_state.thr = float(round(v, 2))

    st.slider("Decision threshold", 0.01, 0.99, step=0.01, key="thr")
    c1, c2 = st.columns(2)
    c1.button("Min-cost", on_click=_set, args=(opts["min_cost"],), width="stretch")
    c2.button("Max-F1", on_click=_set, args=(opts["max_f1"],), width="stretch")
    c1.button("Youden J", on_click=_set, args=(opts["youden_j"],), width="stretch")
    c2.button("Reset 0.5", on_click=_set, args=(0.5,), width="stretch")
    thr = st.session_state.thr
    st.divider()
    st.caption(f"Artifacts: `{ART_DIR}/` · {art['meta'].get('created', '')}")
    st.caption(art["meta"].get("cv", ""))

ctx = {"thr": thr, "cost_fp": cost_fp, "cost_fn": cost_fn}
m = sc.metrics(thr)
imb = A.imbalance_report(art["y"])

st.title("🛫 Airline Satisfaction — Logistic Regression Evaluation")
st.caption(f"{sc.label} · positive class: **{sc.pos_name}** · threshold **{thr:.2f}** · all metrics are out-of-fold")

tab_data, tab_eval, tab_thr, tab_drv, tab_pdf, tab_chat = st.tabs(
    ["1 · Dataset & imbalance", "2 · Model evaluation", "3 · Threshold & cost", "4 · Drivers", "5 · PDF report", "6 · Chat"])

# ----------------------------------------------------------------------------- tab 1
with tab_data:
    a, b, c, d = st.columns(4)
    a.metric("Passengers", f"{imb['n']:,}")
    b.metric("Satisfied rate", f"{imb['pos_rate']:.1%}")
    c.metric("Imbalance ratio", f"{imb['ratio']:.2f} : 1")
    d.metric("Verdict", imb["severity"])
    l, r = st.columns([1, 1])
    with l:
        show(P.fig_class_balance(imb))
    with r:
        st.subheader("What to do about it")
        st.success(imb["strategy"]["headline"])
        for s in imb["strategy"]["steps"]:
            st.markdown(f"- {s}")
        st.caption("Rule of thumb on ratio: <1.5 mild · 1.5–4 moderate · 4–10 strong · >10 severe.")
    if "A_balanced" in art["preds"]:
        st.subheader("Does handling imbalance help here? (Model A, same data)")
        rows = []
        for k in ("A", "A_balanced"):
            s_ = scs[k]; o = A.optimal_thresholds(s_, cost_fp, cost_fn); mm = s_.metrics(o["min_cost"])
            rows.append({"Model": s_.label, "ROC-AUC": s_.summary()["roc_auc"], "PR-AUC": s_.summary()["pr_auc"],
                         "Brier (calibration)": s_.summary()["brier"], "Best-cost threshold": o["min_cost"],
                         "Recall @ best": mm["recall"], "Precision @ best": mm["precision"],
                         "Total cost @ best": cost_fp * mm["fp"] + cost_fn * mm["fn"]})
        st.dataframe(pd.DataFrame(rows).style.format({c_: "{:.4f}" for c_ in
                     ["ROC-AUC", "PR-AUC", "Brier (calibration)", "Recall @ best", "Precision @ best"]} |
                     {"Best-cost threshold": "{:.2f}", "Total cost @ best": "{:,.0f}"}), hide_index=True, width="stretch")
        st.caption("With mild imbalance, class weights barely change ranking quality (AUC); they mostly shift probabilities/threshold.")
    if art.get("segments") is not None:
        st.subheader("Satisfaction by segment")
        show(P.fig_segments(art["segments"]))

# ----------------------------------------------------------------------------- tab 2
with tab_eval:
    st.subheader(f"Metrics at threshold {thr:.2f}")
    rows = []
    for k, s_ in scs.items():
        mm, sm = s_.metrics(thr), s_.summary()
        rows.append({"Model": s_.label, "ROC-AUC": sm["roc_auc"], "PR-AUC": sm["pr_auc"], "Brier": sm["brier"],
                     "Accuracy": mm["accuracy"], "Precision": mm["precision"], "Recall": mm["recall"],
                     "Specificity": mm["specificity"], "F1": mm["f1"], "Bal. acc.": mm["balanced_accuracy"], "MCC": mm["mcc"]})
    st.dataframe(pd.DataFrame(rows).style.format({c_: "{:.4f}" for c_ in pd.DataFrame(rows).columns[1:]}),
                 hide_index=True, width="stretch")
    l, r = st.columns(2)
    with l: show(P.fig_roc(scs, thr, sel))
    with r: show(P.fig_pr(scs, thr, sel))
    l, r = st.columns(2)
    with l: show(P.fig_confusion(m, sc.pos_name, sc.neg_name))
    with r:
        st.markdown("**Reading the matrix**")
        st.markdown(f"- **Recall** {m['recall']:.1%}: of real *{sc.pos_name}* passengers we catch this share.\n"
                    f"- **Precision** {m['precision']:.1%}: of those we flag *{sc.pos_name}*, this share really are.\n"
                    f"- **Specificity** {m['specificity']:.1%}: of real *{sc.neg_name}* passengers we correctly clear.\n"
                    f"- **FP** {m['fp']:,} · **FN** {m['fn']:,}")
    l, r = st.columns(2)
    with l: show(P.fig_hist(sc, thr))
    with r: show(P.fig_calibration(sc))

# ----------------------------------------------------------------------------- tab 3
with tab_thr:
    st.markdown(A.guidance_text(sc, cost_fp, cost_fn))
    sweep = A.add_cost(sc.sweep(501), cost_fp, cost_fn)
    l, r = st.columns(2)
    with l: show(P.fig_sweep(sweep, thr, opts))
    with r: show(P.fig_cost(sweep, thr, opts["min_cost"]))
    st.subheader("Threshold rules compared")
    tt = A.threshold_table(sc, opts, cost_fp, cost_fn)
    st.dataframe(tt.style.format({"threshold": "{:.3f}", "precision": "{:.3f}", "recall": "{:.3f}", "specificity": "{:.3f}",
                                  "f1": "{:.3f}", "accuracy": "{:.3f}", "FP": "{:,.0f}", "FN": "{:,.0f}",
                                  "total_cost": "{:,.0f}"}), hide_index=True, width="stretch")
    bc = A.baseline_costs(sc, cost_fp, cost_fn)
    st.caption(f"Reference — flag everyone: cost {bc['flag_everyone_positive']:,.0f} · flag nobody: cost {bc['flag_nobody']:,.0f}. "
               f"Calibrated-probability rule: threshold ≈ cost_FP/(cost_FP+cost_FN) = {opts['theoretical_if_calibrated']:.2f}.")
    st.download_button("⬇️ Download threshold sweep (CSV)", sweep.to_csv(index=False), "threshold_sweep.csv", "text/csv")

# ----------------------------------------------------------------------------- tab 4
with tab_drv:
    l, r = st.columns(2)
    with l:
        if art.get("coef_B") is not None:
            cb = art["coef_B"].copy()
            if "abs_coef" not in cb: cb["abs_coef"] = cb["coef"].abs()
            show(P.fig_coefs(cb, "Model B coefficients (interpretive)"))
    with r:
        if art.get("shap") is not None:
            show(P.fig_shap(art["shap"]))
    if art.get("coef_A") is not None:
        with st.expander("Model A coefficients (predictive)"):
            st.dataframe(art["coef_A"], hide_index=True, width="stretch")
    if art.get("coef_B") is not None:
        with st.expander("Model B coefficient table (with p-values / CIs when available)"):
            st.dataframe(art["coef_B"], hide_index=True, width="stretch")
    st.caption("Features are standardised: coefficients are log-odds per +1 SD. These are associations, not causal effects.")

# ----------------------------------------------------------------------------- tab 5
with tab_pdf:
    st.write("Builds a PDF with the dataset balance, model comparison, curves, confusion matrix, cost analysis and drivers "
             "using the **current sidebar settings**.")
    if st.button("📄 Generate PDF report", type="primary"):
        with st.spinner("Building PDF…"):
            st.session_state.pdf = R.build_report(art, scs, sel, thr, cost_fp, cost_fn, positive)
    if st.session_state.get("pdf"):
        st.download_button("⬇️ Download report.pdf", st.session_state.pdf, "airline_satisfaction_report.pdf", "application/pdf")

# ----------------------------------------------------------------------------- tab 6
FIG_BUILDERS = {
    "roc": lambda: P.fig_roc(scs, thr, sel), "pr": lambda: P.fig_pr(scs, thr, sel),
    "confusion": lambda: P.fig_confusion(m, sc.pos_name, sc.neg_name),
    "imbalance": lambda: P.fig_class_balance(imb),
    "sweep": lambda: P.fig_sweep(A.add_cost(sc.sweep(501), cost_fp, cost_fn), thr, opts),
    "cost": lambda: P.fig_cost(A.add_cost(sc.sweep(501), cost_fp, cost_fn), thr, opts["min_cost"]),
    "hist": lambda: P.fig_hist(sc, thr), "calibration": lambda: P.fig_calibration(sc),
    "coef": lambda: P.fig_coefs(art["coef_B"].assign(abs_coef=lambda d: d["coef"].abs()), "Model B coefficients")
            if art.get("coef_B") is not None else None,
    "shap": lambda: P.fig_shap(art["shap"]) if art.get("shap") is not None else None,
    "segments": lambda: P.fig_segments(art["segments"]) if art.get("segments") is not None else None,
}

with tab_chat:
    client, model, note = llm()
    if note:
        st.info(note)
    st.caption("Ask about imbalance, ROC, confusion matrix, precision/recall, thresholds, costs, drivers. "
               "Say “plot the ROC curve” or “show confusion matrix” — charts are drawn from real data.")
    st.session_state.setdefault("msgs", [])
    if st.button("Clear chat"):
        st.session_state.msgs = []

    def render_msg(msg):
        if msg.get("content"):
            st.markdown(msg["content"])
        for f in msg.get("figs", []):
            fig = FIG_BUILDERS[f]()
            if fig is not None:
                show(fig)
        if msg.get("sources"):
            with st.expander(f"Sources ({len(msg['sources'])})"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['title']}** (`{s['type']}`) — match {s['score']:.2f}")

    for msg in st.session_state.msgs:
        with st.chat_message(msg["role"]):
            render_msg(msg)

    if q := st.chat_input("Ask about the model…"):
        hist = list(st.session_state.msgs)
        st.session_state.msgs.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                live = C.live_state_text(ctx, sc, opts)
                res = C.respond(q, hist, retriever(ART_DIR, MTIME), live, client, model)
            out = {"role": "assistant", "content": res["text"], "figs": res["figs"],
                   "sources": res["sources"], "kind": res["kind"]}
            render_msg(out)
        st.session_state.msgs.append(out)
