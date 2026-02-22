# Dataset Instructions

## Credit Card Fraud Detection Dataset (Kaggle)

This project uses the [Credit Card Fraud Detection dataset from Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

### Download

1. Create a free Kaggle account at https://www.kaggle.com
2. Go to https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
3. Click **Download** and save `creditcard.csv` into this `data/` folder

### Dataset Structure

| Column | Description |
|--------|-------------|
| `Time` | Seconds elapsed between this transaction and the first transaction |
| `V1`–`V28` | PCA-transformed features (anonymized for privacy) |
| `Amount` | Transaction amount |
| `Class` | `0` = Legitimate, `1` = Fraudulent |

- **Total transactions:** 284,807
- **Fraudulent:** 492 (~0.17%)

### Synthetic Data Fallback

If `creditcard.csv` is not present, the scripts automatically generate a
synthetic dataset with the same structure so you can run all experiments
without a Kaggle account.
