# Diabetes Prediction using Machine Learning

End-to-end project to predict diabetes (binary classification) using the **Pima-like** feature schema.
A small **synthetic demo dataset** is included so you can run training immediately.

> For real experiments, replace `data/diabetes.csv` with the Pima Indians Diabetes dataset from Kaggle or UCI.

## Structure
```
diabetes_prediction_project_full/
├─ data/
│  └─ diabetes.csv              # demo dataset (synthetic)
├─ src/
│  ├─ utils.py                  # preprocessing helpers
│  └─ train.py                  # training, evaluation, model export
├─ app/
│  └─ app.py                    # Streamlit app for inference
├─ models/                      # saved scaler/model after training
├─ reports/                     # saved metrics/plots
├─ requirements.txt
└─ README.md
```

## Quickstart
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python src/train.py
streamlit run app/app.py
```

**Educational use only — not medical advice.**
"# Diabetes-prediction-project" 
