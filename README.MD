# Credit Card Fraud Detection

Detecting fraudulent card transactions in a dataset where only **0.17%** of transactions are fraud. A tuned XGBoost model catches **75% of fraud on the test set with 2 false alarms among ~56,650 legitimate transactions**, compared with 13 false alarms for logistic regression at similar recall.

The project focuses on doing the evaluation properly: metrics that suit imbalanced data, no leakage, thresholds chosen on training data only, and a test set used once.

## The problem

Fraud is rare, so accuracy is misleading: a model that never flags anything is ~99.8% accurate and catches nothing. I evaluate with **precision, recall and PR-AUC**, and compare models at a fixed recall target (80%) so the trade-off is explicit: how many false alarms does each model need to catch the same share of fraud?

## Data

[Kaggle: Credit Card Fraud Detection (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): European card transactions over two days.

- 284,807 transactions, 492 fraud. After removing 1,081 exact duplicates (19 of them fraud): 283,726 rows, 473 fraud.
- Features `V1`-`V28` are anonymized PCA components, plus `Time` (seconds since the first transaction), `Amount`, and the target `Class`.
- The dataset is not included in this repo. Download `creditcard.csv` into `data/raw/`.

## Approach

1. **EDA** ([`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)): class balance, duplicates, `Amount` distribution by class, fraud rate by hour, and which `V` features separate the classes.
2. **Modeling** ([`notebooks/02_model_trainer.ipynb`](notebooks/02_model_trainer.ipynb)):
   - Stratified 80/20 split after dropping duplicates (avoids leakage from copies of a row landing in both sets).
   - `RobustScaler` on `Amount` (heavy outliers) inside a pipeline, so scaling is fit on training data only. `Time` was dropped: with two days of data it added nothing.
   - Eight candidates: logistic regression (plain, balanced class weights, SMOTE), Random Forest (plain, SMOTE) and XGBoost (plain, positive-class weight, SMOTE).
   - **Model and threshold chosen with 5-fold out-of-fold predictions on the training set.** SMOTE runs inside the pipeline so held-out folds are never resampled.
   - **Test set evaluated once**, at thresholds fixed beforehand.

## Results

Precision at 80% recall (out-of-fold, training set, 378 fraud cases):

| Model                                          | Precision at 80% recall |
| ---------------------------------------------- | ----------------------- |
| Logistic regression (plain / balanced / SMOTE) | 0.76 / 0.77 / 0.78      |
| Random Forest (plain / SMOTE)                  | 0.93 / 0.94             |
| XGBoost (plain / weighted / SMOTE)             | 0.94 / 0.94 / 0.94      |

Test set (95 fraud cases, thresholds chosen on training data):

| Model                     | Frauds caught | Missed       | False alarms | Precision      | Recall         | PR-AUC         |
| ------------------------- | ------------- | ------------ | ------------ | -------------- | -------------- | -------------- |
| Logistic regression       | 73            | 22           | 13           | 0.85           | 0.77           | 0.69           |
| Random Forest             | 71            | 24           | 4            | 0.95           | 0.75           | 0.79           |
| **XGBoost (final)** | **71**  | **24** | **2**  | **0.97** | **0.75** | **0.83** |

![Precision-recall curves](fraud-detection\reports\figures\all_models_pr_curve.png)

### Key findings

- **Tree models beat logistic regression** by a wide margin: about the same recall with roughly a quarter of the false alarms.
- **Class weights and SMOTE gave no clear gain.** For logistic regression, class weights mostly moved the decision cutoff rather than improving the ranking (the precision-recall curves nearly overlap). For the tree models, all variants are tied within noise.
- **There is a ceiling around 85-88% recall.** Beyond it, every model's precision collapses because the remaining fraud looks like legitimate transactions. From 80% to 85% recall, the tree models give up roughly 5x more false alarms, which is why I fixed the target at 80%.
- **Final model: plain XGBoost**, chosen as the simplest of the tied top models, saved with its decision threshold.

## Limitations

- **The test set has only 95 fraud cases.** Each is ~1% of recall, and one false alarm moves precision noticeably, so the differences among the tree models are not meaningful. I trust the out-of-fold numbers more than the test numbers.
- **Test recall (0.75) fell below the 80% target** the threshold was tuned for. This is within the noise of 95 cases, and I did not adjust the threshold afterwards.
- **The features are anonymized**, so I cannot explain why a transaction is flagged.
- **The data covers only two days**, so time-of-day patterns are unreliable and drift is untested.
- **No hyperparameter tuning**: the Random Forest and XGBoost use common starting settings.
- **The 80% recall target is a choice.** The right operating point depends on the real cost of a missed fraud versus a false alarm, which this dataset cannot tell me.
- Tree-model thresholds are score cutoffs, not calibrated probabilities.

## How to run

```bash
git clone https://github.com/ayushmehraa/fraud-detection.git
cd fraud-detection
python -m venv .venv
.venv\Scripts\activate          # Windows; use `source .venv/bin/activate` on Mac/Linux
pip install -r requirements.txt
```

1. Download `creditcard.csv` from Kaggle and place it in `data/raw/`.
2. Run the notebooks in order (`01_eda.ipynb`, then `02_model_trainer.ipynb`), or train and save the final model from the command line:

```bash
python -m src.train
```

This writes `models/fraud_model.joblib` (fitted pipeline plus decision threshold).

## Project structure

```
fraud-detection/
├── data/raw/                  # dataset (not tracked)
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_model_trainer.ipynb
├── src/
│   ├── data.py                # load and clean
│   ├── features.py            # train/test split
│   ├── train.py               # pipelines, CV threshold selection, save model
│   └── evaluate.py            # threshold and metric helpers
├── models/                    # saved model (not tracked)
├── reports/figures/
└── requirements.txt
```

## Next steps

- Tune XGBoost and the Random Forest with a randomized search.
- Choose the threshold from assumed costs of missed fraud versus false alarms.
- Analyze the missed frauds and look at feature importance.
- A small demo app that loads the saved model and scores uploaded transactions.
