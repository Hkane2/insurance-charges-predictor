# 💰 Medical Insurance Charges Predictor

A Streamlit web app that estimates yearly medical insurance charges from age, sex, BMI, number of children, smoking status and region, using a Linear Regression model with engineered features.

**Test R²: 0.905 · Mean absolute error: ~$2,351** (80/20 split, 1,337 people after removing duplicates)

## Key insight

A plain linear model misses the biggest pattern in this data: smoking and obesity *together* cost far more than either alone. Adding an `is_obese` flag (BMI ≥ 30) and a `smoker × obese` interaction term lets a simple, interpretable model capture it.

In this data:
- Smoking adds roughly **$13,000/year**
- Smoking **plus** BMI ≥ 30 adds roughly **$19,500/year** on top of that

## Features

| Feature | Source |
|---|---|
| `age`, `bmi`, `children` | Raw numeric columns |
| `is_female`, `is_smoker` | Binary encodings |
| `region_southeast` | Southeast indicator (other regions dropped) |
| `is_obese` | BMI ≥ 30 |
| `smoker_obese` | Interaction: `is_smoker × is_obese` |

## Run it locally

```bash
git clone https://github.com/Hkane2/insurance-charges-predictor.git
cd insurance-charges-predictor
pip install -r requirements.txt
streamlit run app.py
```

To print the test scores:

```bash
python train_model.py
```

## Project structure

```
├── app.py            # Streamlit UI – collects inputs, shows predicted charges
├── train_model.py    # Feature engineering, training and evaluation
├── insurance.csv     # Dataset (1,338 rows)
└── requirements.txt
```

## Dataset

[Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance) (Kaggle).

## Disclaimer

A learning project. Real insurance pricing depends on many more factors than this model uses.
