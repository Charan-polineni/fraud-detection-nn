# Credit Card Fraud Detection — Reproducible ML Pipeline

An end-to-end Python demonstration of fraud-risk classification using **50,000 synthetic transactions**. It compares a class-weighted logistic regression baseline with an oversampled neural network, selects the model and review threshold on validation data, and evaluates an untouched test set. No real customer or transaction data is used.

## Architecture

```mermaid
flowchart LR
    A[Synthetic data] --> B[Stratified train / validation / test]
    B --> C[Training only: class weights or oversampling]
    C --> D[Fit baseline and neural network]
    D --> E[Select model and threshold on validation]
    E --> F[Untouched test evaluation]
    E --> G[Local model and review threshold]
    G --> H[Score and flag for human review]
```

## Try it locally

Requires Python 3.12 for the tested dependency versions. From the repository root:

```bash
git clone https://github.com/Charan-polineni/fraud-detection-nn.git
cd fraud-detection-nn
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/generate_data.py
python src/train.py
python src/predict.py
```

The run generates a dataset, trains both models, writes metrics and a confusion matrix under `results/`, saves the selected model and its threshold under `models/`, and scores one example transaction. Generated data and trained models are ignored by Git. Only load the joblib artifact you trained locally; untrusted serialized models can execute code.

## Evaluation protocol

- Fraud prevalence is 2%; accuracy alone hides missed fraud cases.
- Fixed seed (42), stratified 60/20/20 train/validation/test split before oversampling.
- Logistic regression uses class weights; neural network uses training-only oversampling.
- Choose a review score threshold from 0.05 to 0.95 by maximizing validation F1 and select the model by validation F1. No test data is used in model or threshold selection.
- Report precision, recall, F1, ROC-AUC, average precision and confusion counts on the held-out test set. The score is **not calibrated** as a real fraud probability.

### Example results — Python 3.12, synthetic test split (10,000 rows)

| Model | Precision | Recall | F1 | ROC-AUC | Avg. precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.908 | 0.890 | 0.899 | 0.995 | 0.941 |
| Neural network (selected on validation) | 0.961 | 0.870 | 0.913 | 0.997 | 0.959 |

[Complete generated metrics](results/metrics.json) include both validation and test results, thresholds and confusion counts. The selected model has 7 false positives and 26 false negatives in this particular synthetic test. The results are illustrative: deliberately separable data, random stratification, and a small set of features do **not** support production performance claims.

![Held-out confusion matrix](results/confusion_matrix.png)

## Reliability and limitations

- Regression tests verify seeded generation, split isolation, training-only resampling, threshold selection and validated inference input.
- The GitHub Actions workflow runs tests and the complete generate/train/score pipeline on Python 3.12.
- This local portfolio project is separate from employer systems. It is not a live payment decision system or a substitute for human review. Actual deployment would require timestamp-based validation, data drift monitoring, calibration, secure artifact storage and business-defined cost thresholds.
- Future improvements: versioned experiment tracking, an authenticated scoring service, realistic temporal validation and drift simulation.

The demo is AI-assisted, with the implemented pipeline and validation documented in its pull request.

## Design decisions

Use a seeded stratified split on synthetic data and compare a class-weighted logistic regression baseline with a neural network. Select the model and threshold on validation data before evaluating the held-out test set.

A random split is convenient for this synthetic fixture but cannot measure temporal drift. With authorized timestamped data, use time-based splits, calibration, drift monitoring and a secured scoring service.
