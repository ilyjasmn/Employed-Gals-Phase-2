# Credit Score Classifier

Streamlit app that predicts a customer's credit score bracket (**Poor / Standard / Good**)
from their monthly financial snapshot, using an XGBoost model.

**Live app:** _add your Streamlit link here after deploying_

## Team Employed Gals

Radha Bhaskarwar, Ava Fox, Jasmin Porto, Sophia Miga, Maddie Matthews, Alexandra Zannerio

Streamlit app by Jasmin Porto.
Course: CIS 412, Arizona State University

## Project overview

- **Goal:** classify a customer's credit score bracket to reduce manual credit assessment effort and support data-driven loan decisions.
- **Problem type:** supervised multiclass classification (Poor / Standard / Good).
- **Models:** multinomial logistic regression (baseline), XGBoost (final model), Random Forest (feature importance).
- **Main concern:** Poor customers wrongly predicted as Good.

| Model | Accuracy | Poor Recall | Poor → Good Errors |
|---|---|---|---|
| Logistic Regression | 66.0% | 55.3% | 537 (9.3%) |
| XGBoost | 75.0% | 70.8% | 337 (5.8%) |

## Files

| File | Purpose |
|---|---|
| `CreditScore_Phase2.ipynb` | Colab notebook: cleaning, modeling and evaluation |
| `app.py` | The Streamlit app (Predict, Model Comparison, Feature Importance, About) |
| `train_model.py` | Cleans the data, trains the XGBoost pipeline, saves `model.joblib` + `meta.json` |
| `model.joblib` | Trained pipeline (preprocessing + XGBoost) |
| `meta.json` | Input ranges, defaults and category options for the app form |
| `requirements.txt` | Python dependencies |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Retrain the model (optional)

Download `train.csv` from the dataset page below, put it in a `data/` folder, then:

```bash
python train_model.py data/train.csv
```

## Data

[Credit Score Classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification)
by [Rohan Paris](https://www.kaggle.com/parisrohan) on Kaggle (`train.csv`, `test.csv`).
The raw data files are not included in this repo. See the Kaggle page for the dataset's license and terms.

## Built with

[Streamlit](https://streamlit.io), [XGBoost](https://xgboost.readthedocs.io),
[scikit-learn](https://scikit-learn.org), [pandas](https://pandas.pydata.org)

## Notes

- Educational project, not a real credit decision tool.
- The notebook results use a random row split. The app's About tab also reports a stricter check that holds out whole customers.
