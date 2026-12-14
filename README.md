# SBA Loan Default Predictor

Predicts whether a U.S. Small Business Administration loan will be **paid in full or charged off**, using the public SBA national loan dataset (~900K loans, 1987–2014).

## Data

[Should This Loan be Approved or Denied?](https://www.kaggle.com/datasets/mirbektoktogaraev/should-this-loan-be-approved-or-denied) (Kaggle, `SBAnational.csv`). Download it into the repo root; it isn't committed because of its size.

## Approach

1. **Cleaning:** drop rows missing key fields, parse currency strings, fix fiscal-year typos.
2. **Feature engineering:** industry from the first two NAICS digits, franchise and new-business flags, revolving-credit and LowDoc flags, days from approval to disbursement.
3. **Models:** decision tree baseline vs. a scaled logistic regression pipeline, evaluated with a held-out test set and 5-fold cross-validation.

## Results

| Model | Accuracy | Default-class recall | Default-class F1 |
|---|---|---|---|
| Decision tree | _fill in_ | _fill in_ | _fill in_ |
| Logistic regression | _fill in_ | _fill in_ | _fill in_ |

_~18% of loans default, so recall/F1 on the default class matter more than overall accuracy._

## Run it

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python model.py
```
