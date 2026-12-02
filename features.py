"""Подготовка признаков автомобиля."""
import numpy as np
import pandas as pd

NUMERIC = ["year", "km_driven", "mileage", "engine", "max_power"]
CATEGORICAL = ["fuel", "seller_type", "transmission", "owner"]
FEATURES = NUMERIC + CATEGORICAL + ["seats"]
TARGET = "selling_price"


def parse_features(frame):
    """Отделяет число от единиц измерения. Пропуски заполняет обученный пайплайн."""
    missing = [c for c in FEATURES if c not in frame]
    if missing:
        raise ValueError("Отсутствуют столбцы: " + ", ".join(missing))
    result = frame.loc[:, FEATURES].copy()
    for col in ["mileage", "engine", "max_power"]:
        # Убираем единицы: и "74 bhp", и "74bhp" превращаются в 74.
        text = result[col].astype("string").str.strip()
        number = text.str.replace(r"[a-zA-Z/].*$", "", regex=True)
        result[col] = pd.to_numeric(number, errors="coerce").astype(float)
    for col in ["year", "km_driven", "seats"]:
        result[col] = pd.to_numeric(result[col], errors="coerce").astype(float)
    return result.replace([np.inf, -np.inf], np.nan)
