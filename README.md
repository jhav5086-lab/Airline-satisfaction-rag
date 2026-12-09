# 🛫 Airline Satisfaction — Logistic Regression Evaluation App

The **notebook does all modelling**. This app **evaluates** the notebook's saved out-of-fold predictions:
dataset/imbalance analysis, ROC / PR / confusion matrix, threshold and cost analysis, a PDF report,
and a grounded chat. Nothing is retrained in the app.

## Workflow
1. Run your notebook, then paste and run `1_export_artifacts_cell.py` as the last cell → creates `artifacts/`.
2. Put `artifacts/` next to `app.py`.
3. `pip install -r requirements.txt` → `streamlit run app.py`
4. (Optional chat LLM) add `GROQ_API_KEY` to `.streamlit/secrets.toml` or Streamlit Cloud secrets.
   Without it the chat still returns retrieved facts and real charts.

## Layout
```
app.py                       Streamlit UI (6 tabs)
analysis.py                  metrics, imbalance verdict, cost-optimal thresholds (no UI, no LLM)
plots.py                     all figures (shared by app, PDF, chat)
report.py                    PDF builder
chat.py                      chunks from artifacts + typo-tolerant retrieval + Groq answer
eval_cases.json, run_eval.py   chat regression tests (32 multi-turn cases)
artifacts/                   written by the notebook (predictions.npz, coefficients_*.csv, ...)
corpus.json                  optional: extra curated chunks (levers, recommendations, caveats)
```
No `embeddings/` folder needed: the chat index is rebuilt from `artifacts/` at startup.

## Tabs
| Tab | What it shows |
|---|---|
| Dataset & imbalance | class counts, ratio, verdict, recommended strategy, effect of `class_weight='balanced'` |
| Model evaluation | AUC, PR-AUC, Brier, precision, recall, specificity, F1, MCC; ROC, PR, confusion matrix, calibration |
| Threshold & cost | cost_FP / cost_FN → min-cost threshold; metrics vs threshold; rules compared |
| Drivers | coefficients, SHAP, segments |
| PDF report | one-click report for the current settings |
| Chat | questions + real charts ("plot the ROC curve", "show confusion matrix") |

## Choosing metrics by cost
- **FP costs more** → watch **precision / specificity**, raise the threshold.
- **FN costs more** → watch **recall (sensitivity)**, lower the threshold.
- Equal costs → F1 / balanced accuracy, threshold near 0.5.
Use the sidebar "Positive class" toggle so FP/FN match your business meaning.

## Testing the chat
`eval_cases.json` holds multi-turn cases (false premises, exact refusals, "why" after a refusal, prompt injection,
small talk, chart memory, FP/FN advice). Checks: `contains_all`, `contains_any`, `not_contains`, `exact`, `starts_with`,
`max_chars`, `cites`, `no_warning`, `no_sources`, `charts_min`, `figs_include`, `retrieves`.

```
python run_eval.py --offline     # free, no API key: small talk, gate refusals, charts, retrieval
python run_eval.py               # full: also runs the LLM-dependent checks (needs GROQ_API_KEY)
python run_eval.py --only roc-plot -v
```
Offline mode reports how many LLM-dependent checks it skipped. Add a case whenever the chat gets something wrong.
Expected numbers in cases (44.4, 1.25, 0.94, 0.92) come from your dataset/notebook; edit them if you retrain.

## Notes
All metrics are out-of-fold. Coefficients are per +1 SD and are associations, not causal effects.
The dataset appears synthetic; real-world performance may differ.
