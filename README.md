# Credit Score Classifier

Streamlit app that predicts a customer's credit score bracket (**Poor / Standard / Good**)
from their monthly financial snapshot, using an XGBoost model.
Team Project - Employed Gals.

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app (Predict, Model Comparison, Feature Importance, About) |
| `train_model.py` | Cleans the data, trains the XGBoost pipeline, saves `model.joblib` + `meta.json` |
| `model.joblib` | Trained pipeline (preprocessing + XGBoost) |
| `meta.json` | Input ranges, defaults and category options for the form |
| `requirements.txt` | Python dependencies |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Retrain the model (optional)

Put `train.csv` in a `data/` folder (it is git-ignored), then:

```bash
python train_model.py data/train.csv
```

## Deploy (Streamlit Community Cloud)

1. Push this repo to GitHub.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, choose this repo, branch `main`, main file `app.py`.
4. Click **Deploy**.

## Notes

- Educational project, not a real credit decision tool.
- Our main concern is Poor customers wrongly predicted as Good.
