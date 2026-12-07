# TataPlay Subscriber Retention & Support Copilot

## Overview

This project builds a data-driven subscriber retention workflow and an offline support copilot using the supplied TataPlay synthetic dataset. It covers data cleaning and SQL analysis (Part A), churn prediction (Part B), subscriber segmentation and revenue-at-risk prioritisation (Part C), and LLM-style ticket and policy workflows (Part D).

The supplied `generate_data.py` and `mock_llm.py` are retained as project inputs. The default LLM integration uses the offline mock so the project can be reproduced without a hosted model API key.

## Reproduce

Run commands from the **TataPlay project root** (the folder containing `generate_data.py`, `mock_llm.py`, `requirements.txt`, `data/`, `outputs/`, `sql/` and `src/`).

### 1. Create the environment and install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install scikit-learn==1.9.1 scipy joblib pydantic==2.14.4 langchain-core==1.8.4 chromadb==1.5.9 onnxruntime
```

The ONNX embedding option avoids the PyTorch dependency used by the Sentence Transformers embedding option. In PowerShell, set it before running the RAG or Copilot scripts:

```powershell
$env:CHROMA_EMBEDDING="onnx"
```

### 2. Generate the raw data

```powershell
python generate_data.py
```

The supplied generator reports 2,415 subscriber rows, 13,055 raw recharge rows, 150 tickets and five policy files. Generated data is synthetic.

### 3. Run the project in order

```powershell
python src/clean_data.py
python src/store_query.py
python src/build_model_table.py
python src/cluster_segments.py
python src/profile_segments.py
python src/spend_model.py
python src/revenue_at_risk.py
python src/ticket_classifier.py
python src/ticket_extractor.py
python src/rag_assistant.py
python src/copilot.py
```

`src/build_model_table.py` and `src/copilot.py` both use the shared feature-building functions in `src/features.py`. Do not replace this with a separate feature calculation in the Copilot.

The project uses the cutoff date **31 March 2026** for the six-month recharge features. `src/copilot.py` reads the Part A SQLite database and uses the same shared feature functions as Part B to rebuild the subscriber feature row before scoring.

### 4. Key generated outputs

- Clean data: `data/clean/subscribers.csv`, `data/clean/recharges.csv`, `data/clean/plans.csv`
- SQLite database: `data/tataplay.db`
- Modelling and evaluation: `outputs/modelling_table.csv`, `outputs/churn_model.joblib`, `outputs/test_scores.csv`
- Segmentation and prioritisation: `outputs/segments.csv`, `outputs/segment_profile.csv`, `outputs/retention_priority.csv`
- Ticket workflows: `outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`
- Policy RAG: `outputs/rag_eval.csv`
- Retention Copilot: `outputs/retention_briefs.jsonl`, `outputs/copilot_readme_summary.md`

## Part A – Data Cleaning and SQL

### Data cleaning

The generated subscriber source contains 2,415 rows. The cleaned subscriber table contains **2,400 unique subscribers** after removing duplicate subscriber records. City values are standardised to the seven required cities: Bengaluru, Chennai, Delhi, Hyderabad, Kolkata, Mumbai and Pune. The cleaning checks include the expected city distribution, auto-renew values, missing ages and missing payment modes.

The raw recharge file contains **13,055 rows**. The cleaning process:
- removes 60 exact duplicate recharge rows;
- removes 10 rows referencing unknown subscribers;
- normalises recharge status to lowercase;
- converts `amount_inr` to numeric and rebuilds 364 missing or non-numeric amounts using the subscriber's monthly recharge value;
- parses recharge dates; and
- copies the plans table unchanged.

The cleaned recharge file contains **12,985 rows**: 11,442 successful, 1,422 failed and 121 pending. The total successful recharge amount is **INR 6,457,573**. No invalid recharge dates remained after parsing.

### SQLite and SQL analysis

`src/store_query.py` stores the three cleaned tables (`subscribers`, `recharges` and `plans`) in `data/tataplay.db`, then reads and executes the four statements in `sql/queries.sql`.

The four queries cover:
1. Successful recharge revenue by plan, including total and average revenue and unique subscribers. Q1 is cross-checked against a pandas groupby result.
2. Subscribers without any successful recharge, using an outer-join pattern so subscribers with no successful recharge are not silently excluded. The validation expects 76 subscribers, including 68 with zero tenure.
3. Subscriber spend ranking within each city using `RANK()`, `DENSE_RANK()` and `ROW_NUMBER()`. The script validates the expected rank-one counts and the first four Kolkata rows.
4. A running total of successful recharges for subscriber `TP00010`. The validation expects five rows and a final running total of INR 2,490.

Run `python src/store_query.py` only after `sql/queries.sql` exists and the cleaned CSV files have been generated.

## Part B – Churn Prediction

### Feature engineering and leakage control

The modelling table contains **2,400 subscribers** and 20 source/target columns. Recharge features are calculated over the six-month window from **1 October 2025 to 31 March 2026**:
- `n_success_6m`;
- `n_failed_6m`; and
- `recency_days`, measured from the cutoff date to the last successful recharge.

The leakage-prone fields `closure_request_logged` and `next_cycle_recharge_inr` are excluded from the model features. Missing values are handled within the fitted preprocessing pipeline. The recorded preprocessing summary reports 31 transformed columns and zero missing values after transformation for training, validation and test sets.

### Split, model selection and test performance

The data split is stratified: 20% is held out as the test set, and the remaining development data is split into training and validation sets (75%/25%). Preprocessing is fitted within the training pipeline; cross-validation and tuning use training rows; the alert threshold is selected on validation costs; the test set is reserved for final evaluation.

**Selected model:** Random Forest  
**Selected alert threshold:** 0.30  
**Validation cost:** INR 53,100

| Test policy | TN | FP | FN | TP | Recall | F1 | Total cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest, threshold 0.30 | 310 | 67 | 29 | 74 | 0.7184 | 0.6066 | INR 54,900 |
| Logistic Regression, threshold 0.20 | 275 | 102 | 17 | 86 | 0.8350 | 0.5911 | INR 51,000 |
| No action | 377 | 0 | 103 | 0 | 0.0000 | 0.0000 | INR 123,600 |
| Offer everybody | 0 | 377 | 0 | 103 | 1.0000 | 0.3533 | INR 113,100 |

The Random Forest was selected on **validation cost**, not test performance. Its test cost of INR 54,900 is below the stated INR 74,160 cost limit (60% of the no-action cost). Test recall is 0.7184 and F1 is 0.6066.

The held-out test set contains **480 subscribers**: 377 with `churned = 0` and 103 with `churned = 1`. The saved pipeline is `outputs/churn_model.joblib`; the test probabilities and actual outcomes are in `outputs/test_scores.csv`. The persisted pipeline was reloaded and reproduced the original test-set binary predictions.

### Explainability

The five largest Random Forest feature importances are:

| Feature | Importance |
|---|---:|
| `support_calls_90d` | 0.1961 |
| `recency_days` | 0.0906 |
| `tenure_months` | 0.0818 |
| `n_success_6m` | 0.0786 |
| `hd_hours_per_week` | 0.0668 |

The Logistic Regression coefficients provide a directional cross-check: `support_calls_90d` (+1.0747) and `n_failed_6m` (+0.2111) are positively associated with predicted churn, while `tenure_months` (-0.5112) is negatively associated with predicted churn. These are model associations, not causal effects.

## Part C – Segmentation and Revenue at Risk

### Subscriber segmentation

K-means was evaluated for K values from 2 through 8 using standardised `tenure_months`, `hours_watched_per_week` and `monthly_recharge_inr`. The selected segmentation uses **K = 4** across all 2,400 subscribers.

| Segment | Subscribers | Mean tenure (months) | Mean viewing hours/week | Mean monthly recharge | Observed churn rate |
|---|---:|---:|---:|---:|---:|
| Casual Subscribers | 593 | 23.58 | 7.08 | INR 301.33 | 22.43% |
| Engaged Viewers | 543 | 34.16 | 22.24 | INR 559.73 | 13.44% |
| Premium | 480 | 34.20 | 33.64 | INR 942.32 | 10.63% |
| At-Risk | 784 | 6.32 | 14.85 | INR 513.51 | 32.78% |

The At-Risk segment has the shortest mean tenure and the highest observed churn rate among the four segments. Segment labels and subscriber assignments are stored in `outputs/segments.csv`; the profiles are in `outputs/segment_profile.csv`.

### Spend prediction and revenue-at-risk prioritisation

The Ridge spend model is trained on non-churned subscribers, using the seven specified subscriber predictors and a training-only cross-validated alpha search. On its holdout set, the reported Ridge result is R² **0.992995**, MAE **INR 20.1564** and RMSE **INR 24.7010**.

The revenue-at-risk workflow scores the Part B test subscribers, predicts their next recharge value, joins the segment label and ranks the top 15 by estimated revenue at risk. The top 15 in `outputs/retention_priority.csv` have a combined estimated revenue at risk of **INR 8,716.53**; 12 of those 15 have `churned = 1` in the held-out test data.

**Interpretation caution:** this top-15 list is drawn from the Part B test set, whose actual churn labels are available for retrospective evaluation. It is a prioritisation demonstration, not a prospective production cohort.

## Part D – Support and Retention Copilot

### LLM client

`src/llm_client.py` provides a `call_llm` interface with the same message payload shape for the offline `mock_llm.py` and an optional live chat-completion endpoint. Mock mode is the default. Live mode requires `LLM_MODE=live` and `OPENROUTER_API_KEY`; no API key is stored in the repository.

The client:
- returns the assistant message content from a successful response;
- raises an explicit client error for HTTP 401 and 404 rather than retrying them;
- retries HTTP 429 responses up to three times, with exponential delays; and
- returns truncated content while logging a warning when `finish_reason` is `length`.

The project should be run in mock mode for the reproducible demonstrations. The mock's call counter must be reset between independent demonstrations or evaluation runs. The supplied project archive does not include a saved transcript of the four standalone `call_llm` demonstrations, so their individual request/response outputs are not reproduced as numeric results in this README; run the demonstrations and retain their terminal output as submission evidence.

### Ticket classification and prompt comparison

`src/ticket_classifier.py` runs three prompt variants for the four supported ticket categories: a weak prompt, a strong zero-shot prompt and a few-shot prompt. It processes **146 readable labelled tickets** (the four unreadable `...` ticket texts are excluded from classification). The saved `outputs/ticket_classification.csv` contains the strong zero-shot predictions in the `zero_shot` column and few-shot predictions in the `few_shot` column; it does not persist the weak-prompt predictions.

| Saved prompt strategy | Correct predictions | Accuracy |
|---|---:|---:|
| Strong zero-shot | 123 / 146 | 84.25% |
| Few-shot | 142 / 146 | 97.26% |
| Weak prompt | Not present in the saved CSV | Not reported |

The weak prompt is executed by the script, but its ticket-level predictions and accuracy are not written to the supplied output artifact. They are therefore not assigned an estimated score here. The few-shot prompt improves accuracy over the saved strong zero-shot result on this labelled subset. These scores describe the supplied synthetic ticket set and should not be interpreted as real-world model performance.

### Structured ticket extraction

`src/ticket_extractor.py` validates extracted ticket fields with Pydantic and retries invalid model responses. Tickets that remain invalid after the retry process are recorded for manual review rather than terminating the run.

`outputs/ticket_extractions.jsonl` contains **150 records**:
- **118** valid on the first attempt;
- **28** valid after a retry; and
- **4** marked `manual_review`.

Therefore, **146 of 150** tickets produced validated structured records, and the extraction run retained all 150 ticket outcomes without crashing. The schema constrains category to the five allowed values, urgency to integers from 1 to 5, and refund intent to a boolean.

### Policy retrieval and grounded answering

`src/rag_assistant.py` chunks the five policy files, embeds the chunks in an in-memory Chroma collection using cosine similarity, retrieves the top three chunks and applies a rejection threshold of **0.32**. The default chunk configuration is **400 characters with 60 characters overlap**.

For the 16-question policy evaluation:
- the expected policy file appears in the top three for **12 / 12** answerable questions;
- the expected policy file is ranked first for **12 / 12** answerable questions;
- answerable top-one similarity ranges from **0.334 to 0.637**, with a mean of **0.514**;
- the four unanswerable top-one similarities are **0.069, -0.047, 0.295 and 0.304**;
- all **4 / 4** unanswerable questions return the exact fallback: `I don't have enough information to answer that.`;
- all **12 / 12** answerable model responses contain the expected policy fact; and
- the ungrounded prompt produces the same confident mock answer for all four unanswerable questions, demonstrating why retrieval context and a rejection rule are needed.

The keyword baseline identifies the correct top-one policy for **9 / 12** answerable questions.

#### Chunk-size comparison

| Chunk size / overlap | Total chunks | Expected facts present in top three | Grounded answers containing expected fact |
|---|---:|---:|---:|
| 400 / 60 | 13 | 12 / 12 | 12 / 12 |
| 200 / 30 | 25 | 11 / 12 | 8 / 12 |

The smaller chunks create more retrieval units but split some policy statements across chunk boundaries, reducing the number of expected facts available to the model. The 0.32 rejection threshold is close to the highest unanswerable similarity (0.304), so borderline retrievals should be monitored.

Detailed question-level results are in `outputs/rag_eval.csv`.

### Retention Copilot

`src/copilot.py` creates a retention brief for each of the **15** subscribers in `outputs/retention_priority.csv`.

For each subscriber, it:
1. reads tenure and recharge-derived values from the Part A SQLite database using SQL;
2. uses the shared Part B feature-building functions in `src/features.py` to rebuild the complete feature row as of 31 March 2026;
3. converts SQLite `None` values to `NaN` before pipeline scoring;
4. loads `outputs/churn_model.joblib`, re-scores the subscriber and asserts agreement with the priority-file probability to four decimal places;
5. derives the risk band using High ≥ 0.40, Medium ≥ 0.20 and Low < 0.20;
6. joins the segment name and retrieves the top three policy chunks;
7. sends the required facts and policy context to the model; and
8. validates the returned JSON with Pydantic and checks the subscriber ID, risk band and policy filename.

**Actual results from this project run: 15 / 15 valid and consistent briefs.**

| Risk band | Subscribers |
|---|---:|
| High | 14 |
| Medium | 1 |
| Low | 0 |

| Recommended action | Subscribers |
|---|---:|
| Auto-renew setup call and 7-day grace extension | 4 |
| Loyalty discount of 15% on the next three recharges | 4 |
| Free add-on pack for 2 months | 6 |
| No retention offer applies; keep monitoring the account | 1 |

The actions were checked against `data/policies/retention_offers_policy.txt`:

| Subscriber condition | Required retention action |
|---|---|
| High risk and at least 3 failed recharges in the last six months | Auto-renew setup call and 7-day grace extension instead of a discount |
| Otherwise High risk and tenure of at least 12 months | 15% loyalty discount on the next three recharges |
| Otherwise High risk | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer |

All 15 briefs carry `retention_offers_policy.txt` as their policy source. The exact per-subscriber facts and validated briefs are written to `outputs/retention_briefs.jsonl`; the run summary is in `outputs/copilot_readme_summary.md`.

## Limitations and Next Steps

1. **Synthetic data:** subscriber, recharge and ticket data are generated for the assignment. The reported model metrics and prompt scores do not establish real-world performance.
2. **Single observation window:** recharge behaviour is derived from one six-month window ending 31 March 2026. Seasonality, longer-term behaviour changes and future data drift are not evaluated.
3. **Offline deterministic mock:** `mock_llm.py` is deterministic and rule-driven. It supports reproducible testing of request handling and prompt structure, but it does not demonstrate the reasoning, reliability or variability of a production LLM.
4. **Test-set-based priority list:** the 15 retention-priority subscribers are selected from the Part B held-out test set, where actual churn outcomes are known. This is retrospective analysis, not a forward-looking operational trial.
5. **Narrow retrieval margin:** the rejection threshold (0.32) is only slightly above the closest unanswerable similarity (0.304). Embedding model or runtime changes may affect borderline cases.
6. **Simplified offer eligibility:** the retention rule demonstration does not fully operationalise every policy eligibility condition, such as checking whether a subscriber accepted an offer within the previous 180 days or has an active closure request. Production use should enforce all eligibility and approval controls before an offer is made.
7. **No live operational integration:** the project does not send customer communications, update subscriptions or execute retention offers. Human review and secure integration would be required before production use.

**Next steps:** evaluate on a genuinely future subscriber cohort; add policy eligibility checks for prior offers and closure requests; monitor retrieval performance with reviewed questions; test a secured production LLM endpoint; and require human approval before any customer-facing retention action.

---

## Repository structure

```text
TataPlay/
├── generate_data.py
├── mock_llm.py
├── requirements.txt
├── README.md
├── data/
│   ├── raw/
│   ├── clean/
│   ├── policies/
│   └── tataplay.db
├── sql/
│   └── queries.sql
├── src/
│   ├── clean_data.py
│   ├── store_query.py
│   ├── features.py
│   ├── build_model_table.py
│   ├── cluster_segments.py
│   ├── profile_segments.py
│   ├── spend_model.py
│   ├── revenue_at_risk.py
│   ├── llm_client.py
│   ├── ticket_classifier.py
│   ├── ticket_extractor.py
│   ├── rag_assistant.py
│   └── copilot.py
└── outputs/
    ├── churn_model.joblib
    ├── test_scores.csv
    ├── segments.csv
    ├── retention_priority.csv
    ├── ticket_classification.csv
    ├── ticket_extractions.jsonl
    ├── rag_eval.csv
    └── retention_briefs.jsonl
```
