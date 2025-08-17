# src/utils.py
import numpy as np
import pandas as pd
from typing import Tuple, List

ZERO_NA_COLS = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]

FEATURES: List[str] = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

TARGET = "Outcome"

def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = set([*FEATURES, TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[ZERO_NA_COLS] = df[ZERO_NA_COLS].replace(0, np.nan)
    for c in ZERO_NA_COLS:
        df[c] = df[c].fillna(df[c].median())
    df = df.drop_duplicates()
    return df

def split_X_y(df: pd.DataFrame):
    X = df[FEATURES]
    y = df[TARGET].astype(int)
    return X, y
