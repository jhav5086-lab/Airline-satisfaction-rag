<div align="center">

# 🛫 Airline Satisfaction — Logistic Regression Evaluation

**An interactive evaluation dashboard, PDF report generator and grounded chat for a trained logistic-regression model — built so every number comes from real computation, not from an LLM.**

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Try_it_now-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://airline-satisfaction-rag-qxbdxjugyx9cdkaw9g5tkj.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Groq](https://img.shields.io/badge/LLM-Groq-F55036?style=for-the-badge)](https://groq.com/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

[**Overview**](#-overview) · [**Try it**](#-try-it-in-60-seconds) · [**Features**](#-features) · [**Quick Start**](#-quick-start) · [**Examples**](#-example-behaviors) · [**Testing**](#-testing) · [**Limitations**](#️-known-limitations) · [**Roadmap**](#️-roadmap)

</div>

---

## 📌 Overview

The **notebook does all the modelling**. This app **evaluates** the notebook's saved out-of-fold predictions and lets stakeholders explore them interactively:

- Is the dataset **imbalanced**, and what should be done about it?
- How good is the model — **ROC, PR, confusion matrix, precision, recall, specificity, F1**?
- If a **false positive costs more** than a false negative (or the reverse), **which threshold should we use?**
- Download everything as a **PDF report**, or just **ask the chat**.

> **Design rule:** numbers and charts are computed by Python from real predictions. The LLM only explains them, and every figure it quotes is checked against the retrieved context. Nothing is retrained inside the app.

---

## 🚀 Try it in 60 seconds

<div align="center">

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://airline-satisfaction-rag-qxbdxjugyx9cdkaw9g5tkj.streamlit.app/)

</div>

1. Open the **Live Demo** above.
2. In the sidebar, set **Cost of a false positive / false negative** (e.g. FP = 1, FN = 5).
3. Click **Min-cost** — the threshold jumps to the cost-optimal value and every tab updates.
4. Go to **Chat** and try one of the questions below.
5. Open **PDF report → Generate** and download your settings as a report.

**Sample questions for the chat**

| Ask | You get |
|---|---|
| `Is this dataset imbalanced?` | real class counts, ratio 1.25 : 1, verdict and recommended handling |
| `show confusion matrix` | the real matrix at your current threshold |
| `plot the ROC curve` / `plot the pr curve` | drawn from the saved predictions |
| `Show me all plots` | six charts in one go |
| `False negatives cost us more — what should I focus on?` | recall, and lower the threshold — with your live numbers |
| `Does class_weight balanced improve AUC here?` | comparison from the balanced model |
| `An odds ratio of 1.5 means a 50% higher probability, correct?` | pushback with the correct interpretation |
| `wht is imbalaced datset?` | typos are fine |

---

## 🎯 Business Context

An airline wants to know **how reliable its satisfaction model is** and **how to set the decision threshold for its real costs**, rather than accept the default 0.5.

| Stakeholder question | Where it is answered |
|---|---|
| *"Is our data imbalanced? Do we need SMOTE?"* | **Dataset & imbalance** tab |
| *"How good is the model, beyond accuracy?"* | **Model evaluation** tab |
| *"Missing an unhappy passenger costs 5× a false alarm — what threshold?"* | **Threshold & cost** tab |
| *"What drives satisfaction?"* | **Drivers** tab (coefficients, SHAP, segments) |
| *"Send me a summary."* | **PDF report** tab |

**Choosing metrics by cost**

| If this costs more… | Watch | Do this to the threshold |
|---|---|---|
| **False positive** | precision, specificity | raise it |
| **False negative** | recall (sensitivity) | lower it |
| Both equal | F1, balanced accuracy | stay near 0.5 |

Use the sidebar **Positive class** toggle (*satisfied* / *dissatisfied*) so "FP" and "FN" match your business meaning.

---

## ✨ Features

### 📊 Dashboard (6 tabs)

| Tab | What it shows |
|---|---|
| **1 · Dataset & imbalance** | class counts, ratio, severity verdict, recommended strategy, effect of `class_weight='balanced'`, segment satisfaction |
| **2 · Model evaluation** | ROC-AUC, PR-AUC, Brier, accuracy, precision, recall, specificity, F1, balanced accuracy, MCC · ROC, PR, confusion matrix, probability histogram, calibration |
| **3 · Threshold & cost** | metrics vs threshold, total-cost curve, min-cost / max-F1 / Youden / cost-ratio thresholds compared, CSV download |
| **4 · Drivers** | Model B coefficients, SHAP importance, full coefficient tables |
| **5 · PDF report** | one-click report for your current model, threshold and costs |
| **6 · Chat** | grounded Q&A with real charts |

### 🎛️ Interactive controls

| Control | Effect |
|---|---|
| Model selector | Model A (predictive) · Model B (interpretive) · Model A with `class_weight='balanced'` |
| Positive class | satisfied / dissatisfied |
| Cost of FP / FN | drives the cost-optimal threshold |
| Threshold slider + **Min-cost · Max-F1 · Youden J · Reset** | every tab, the PDF and the chat follow it |

### 💬 Chat

| Feature | Detail |
|---|---|
| **Real charts** | ROC, PR, confusion matrix, class balance, threshold, cost, calibration, coefficients, SHAP — drawn from data, never from LLM JSON |
| **Typo-tolerant retrieval** | character n-gram TF-IDF over chunks built from your artifacts |
| **Live context** | the chat knows your current threshold, costs and model |
| **Number verification** | figures in answers are checked against retrieved context; unmatched ones get a ⚠️ |
| **Exact refusals** | out-of-scope questions get one fixed sentence; "why?" then explains what data is missing |
| **Pushback** | corrects false premises, causal claims from SHAP, odds-ratio ↔ probability confusion |
| **Local small talk** | greetings, thanks and vague fragments are handled without the LLM |
| **No key needed** | without `GROQ_API_KEY` the chat still returns retrieved facts and charts |

---

## 🧱 Architecture

```
 Notebook (all analysis)                         Streamlit app (evaluation only)
 ───────────────────────                         ───────────────────────────────
 train 5-fold stratified LR   ──export cell──►   artifacts/            ──►  analysis.py  (metrics, costs)
 Model A · Model B · balanced                    predictions.npz             plots.py     (charts)
 coefficients · SHAP · segments                  coefficients_*.csv          report.py    (PDF)
                                                 shap_importance.csv         chat.py      (retrieval + LLM)
                                                 segments.csv, meta.json     app.py       (UI)
```

```
app.py                         Streamlit UI (6 tabs)
analysis.py                    metrics, imbalance verdict, cost-optimal thresholds (no UI, no LLM)
plots.py                       every figure (shared by dashboard, PDF and chat)
report.py                      PDF builder (reportlab)
chat.py                        chunks from artifacts · retrieval · routing · Groq answer
1_export_artifacts_cell.py     paste at the END of the notebook → writes artifacts/
eval_cases.json, run_eval.py   32 multi-turn chat test cases + runner
artifacts/                     generated by the notebook
corpus.json                    optional extra curated chunks (levers, recommendations, caveats)
```

> The old `embeddings/` folder and `sentence-transformers` are **no longer needed** — the chat index is rebuilt from `artifacts/` on startup.

---

## 🚀 Quick Start

### Run it locally

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
```

1. Run your notebook, then paste and run **`1_export_artifacts_cell.py`** as the last cell. It creates `artifacts/` (~8 MB).
2. Put `artifacts/` next to `app.py`.
3. *(Optional, for LLM answers)* create `.streamlit/secrets.toml`:
   ```toml
   GROQ_API_KEY = "your-key"
   # LLM_MODEL = "openai/gpt-oss-120b"   # optional override
   ```
4. Start the app:
   ```bash
   streamlit run app.py
   ```

### Deploy on Streamlit Community Cloud

1. Push `app.py`, the `.py` modules, `requirements.txt` and the `artifacts/` folder to GitHub.
2. Create the app on [share.streamlit.io](https://share.streamlit.io) pointing at `app.py`.
3. Add `GROQ_API_KEY` under **Settings → Secrets**.
4. Update the **Live Demo** link at the top of this README to your app URL.

> Redeploying replaces the earlier RAG demo at the same URL with this version.

---

## 🧪 Example Behaviors

**Imbalance, with real numbers**
> *Is this dataset imbalanced?* → 44.4% satisfied, ratio 1.25 : 1, "mild imbalance"; no resampling needed — tune the threshold instead.

**Cost-aware advice**
> *False negatives cost 5× more.* → focus on recall; the Threshold tab shows the min-cost threshold and exactly how many FP/FN that trades.

**False-premise pushback**
> *The dataset is heavily imbalanced so we must use SMOTE, right?* → No: the ratio is mild; resampling is not needed here.

**Exact refusal, then an honest explanation**
> *What is the average ticket price?* → "The provided model artifacts do not contain this information."
> *why?* → explains which data would be needed and that it is not in the artifacts.

---

## 🧭 Testing

`eval_cases.json` holds 32 multi-turn cases (false premises, exact refusals, "why" after a refusal, prompt injection, small talk, chart memory, FP/FN advice).

```bash
python run_eval.py --offline          # free: small talk, gate refusals, charts, retrieval
python run_eval.py                    # full: also runs LLM-dependent checks (needs GROQ_API_KEY)
python run_eval.py --only roc-plot -v # one case, verbose
```

Checks: `contains_all` · `contains_any` · `not_contains` · `exact` · `starts_with` · `max_chars` · `cites` · `no_warning` · `no_sources` · `charts_min` · `figs_include` · `retrieves`.
Offline mode reports how many LLM-dependent checks it skipped. Add a case whenever the chat gets something wrong. Expected numbers in the cases (44.4, 1.25, 0.94, 0.92) come from the dataset and notebook — edit them if you retrain.

---

## ⚠️ Known Limitations

| Limitation | Detail |
|---|---|
| **Out-of-fold only** | All metrics come from cross-validated predictions; the Kaggle test set has no labels, so there is no hold-out test confusion matrix |
| **Calibration-dependent cost rule** | threshold ≈ cost_FP / (cost_FP + cost_FN) holds only for calibrated probabilities — check the calibration plot; `class_weight='balanced'` breaks it |
| **Costs are inputs** | the app optimises the costs you enter; it has no revenue or cost data of its own |
| **Association, not causation** | coefficients and SHAP describe the model, not causal effects; rating features are strongly correlated (halo effect) |
| **Odds ratios are per +1 SD** | features are standardised; an odds ratio is not a percentage-point change |
| **Synthetic-looking data** | real-world performance may differ |
| **Subtle refusals rely on the LLM** | only obviously unrelated questions are refused locally; the rest depend on the model following the prompt (covered by the eval suite) |
| **Free-tier limits** | Groq has account-level daily token limits; the dashboard, charts and PDF keep working without it |

---

## 🛣️ Roadmap

- [ ] Clickable sample-question buttons and a links panel in the sidebar
- [ ] Upload-your-own CSV of predictions (`y_true`, `proba`) for any binary classifier
- [ ] Hold-out evaluation once labelled test data is available
- [ ] Recalibration option (Platt / isotonic) before cost-based thresholding
- [ ] Threshold sensitivity under uncertain costs (cost ranges instead of a single value)
- [ ] Per-segment metrics and fairness checks

---

<div align="center">

**Built with** Python · scikit-learn · Streamlit · matplotlib · ReportLab · Groq

</div>
