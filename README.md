# Bank Complaint Risk Model

Predicts which bank-account complaints are most likely to end in **customer relief** (money back or a
non-monetary fix), so a compliance team could review the riskiest ones first.

## Data
CFPB Consumer Complaint Database (public, US): checking or savings account complaints received
1 Jul 2024 to 1 Jul 2025 (73,278 rows; 73,234 used).

The data file is not stored in this repo. To reproduce:
1. Open the [CFPB complaint search](https://www.consumerfinance.gov/data-research/consumer-complaints/search/?date_received_min=2024-07-01&date_received_max=2025-07-01&product=Checking%20or%20savings%20account).
2. Choose **Download data**, keep "Filtered results", and download the CSV.
3. Save it in the `data/` folder.

## Method
- Target: complaint closed with monetary or non-monetary relief (about 17% of cases).
- Fields: only what is known when the complaint arrives (issue, sub-issue, sub-product, company,
  state, channel, tags, weekday), so the outcome cannot leak into the prediction.
- Split by time: train Jul 2024 to Jan 2025, validate Feb to Mar 2025, test Apr to Jul 2025.
- Models: logistic regression, decision tree (CART), random forest, gradient boosting, neural network.
- The cut-off is chosen on the validation set and the model is chosen on validation AUC.
- Monitoring: Population Stability Index (PSI) of scores, validation vs test.

## Results (test quarter)
| Model | Test AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Random forest | 0.750 | 0.359 | 0.626 | 0.456 |
| Gradient boosting (chosen on validation) | 0.745 | 0.355 | 0.629 | 0.454 |
| Logistic regression | 0.728 | 0.356 | 0.574 | 0.440 |
| Neural network | 0.687 | 0.347 | 0.516 | 0.415 |
| Decision tree | 0.659 | 0.390 | 0.418 | 0.403 |

- The riskiest 10% of complaints had a relief rate of 46%, against 18.6% overall (2.5x lift).
- The riskiest 20% held 45% of all relief cases.
- PSI was 0.033 (stable).

## Limitations
- The company name is by far the strongest driver (shuffling it cuts AUC by about 0.23).
- Relief is a company decision and is not proof of a regulatory breach.
- US data, one product, one year; complaint text is not used.
- Precision is low, so the model ranks work for review and does not decide cases.

## Run
```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run_analysis.py
```
On Linux or macOS, use `.venv/bin/python` instead. Results are written to `outputs/`.
