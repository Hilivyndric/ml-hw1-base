from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from features import CATEGORICAL, FEATURES, TARGET, parse_features

ROOT = Path(__file__).parent
st.set_page_config(page_title="Цена автомобиля", layout="wide")


@st.cache_resource
def load_model():
    with (ROOT / "model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def training_data():
    raw = pd.read_csv(ROOT / "data/cars_train.csv")
    return raw.drop_duplicates(subset=raw.columns.drop(TARGET))


model = load_model()
data = training_data()
st.title("Цена подержанного автомобиля")
st.caption("Прогноз по объявлениям индийского рынка. Цены указаны в рупиях (₹).")
predict, explore, weights = st.tabs(["Прогноз", "Данные", "Коэффициенты"])
with predict:
    mode = st.radio("Как ввести данные?", ["Один автомобиль", "CSV-файл"], horizontal=True)
    if mode == "Один автомобиль":
        with st.form("car"):
            left, right = st.columns(2)
            fields = {}
            with left:
                fields["year"] = st.number_input("Год выпуска", 1900, 2100, 2015)
                fields["km_driven"] = st.number_input("Пробег, км", 0, 5000000, 65000)
                fields["engine"] = st.number_input("Объём двигателя, см³", 1, 20000, 1248)
                fields["seats"] = st.number_input("Число мест", 1, 40, 5)
                fields["max_power"] = st.number_input("Мощность, bhp", min_value=0., value=85.)
                fields["mileage"] = st.number_input("Экономичность, км/л (для газа — км/кг)", min_value=0., value=20.)
            with right:
                for column, title in zip(CATEGORICAL, ["Топливо", "Продавец", "Коробка передач", "Владелец"]):
                    fields[column] = st.selectbox(title, data[column].dropna().unique())
            submit = st.form_submit_button("Рассчитать цену")
        if submit:
            price = model.predict(parse_features(pd.DataFrame([fields])))[0]
            st.metric("Прогноз цены", f"{price:,.0f} ₹".replace(",", " "))
            if price <= 0:
                st.warning("Модель дала неположительную цену. Для этого сочетания признаков оценка непригодна.")
    else:
        sample = pd.read_csv(ROOT / "data/cars_test.csv", nrows=3)[FEATURES]
        st.download_button("Скачать пример CSV", sample.to_csv(index=False), "example.csv", "text/csv")
        upload = st.file_uploader("CSV с заголовками, разделитель — запятая", type="csv")
        if upload:
            try:
                raw = pd.read_csv(upload)
                x = parse_features(raw)
                if x.empty:
                    raise ValueError("В файле нет автомобилей")
                invalid = raw[FEATURES].notna() & x.isna()
                if invalid.any().any():
                    raise ValueError("Проверьте числовой формат: " + ", ".join(invalid.columns[invalid.any()]))
                prices = model.predict(x)
                output = raw.assign(predicted_price_INR=prices.round(2))
                st.dataframe(output)
                if (prices <= 0).any():
                    st.warning("Для части строк модель дала неположительную цену.")
                st.download_button("Скачать прогнозы", output.to_csv(index=False), "predictions.csv", "text/csv")
            except (ValueError, UnicodeError) as exc:
                st.error(str(exc))
    st.caption("Линейная модель оценивает цену объявления. Состояние машины и история ремонта в данных отсутствуют.")

with explore:
    st.subheader("Цены и мощность в обучающей выборке")
    st.caption(f"{len(data):,} объявлений после удаления повторов. В обоих графиках цена показана в логарифмической шкале.".replace(",", " "))
    left, right = st.columns(2)
    fig, ax = plt.subplots(figsize=(6, 4))
    price = data[TARGET]
    ax.hist(price, bins=np.geomspace(price.min(), price.max(), 38), color="#346697")
    ax.set(xscale="log", xlabel="Цена, ₹", ylabel="Количество объявлений")
    left.pyplot(fig)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(parse_features(data)["max_power"], price, s=6, alpha=.25, color="#308577")
    ax.set(yscale="log", xlabel="Мощность, bhp", ylabel="Цена, ₹")
    right.pyplot(fig)
    plt.close(fig)

with weights:
    st.subheader("Как признаки меняют прогноз Ridge")
    st.write("Числовой коэффициент — изменение цены при росте признака на одно стандартное отклонение. "
             "Категориальный — разница с базовой категорией при остальных равных.")
    features = model.named_steps["features"]
    names = features.get_feature_names_out()
    coef = pd.Series(model.named_steps["model"].coef_, index=names)
    n = st.slider("Сколько коэффициентов показать", 1, len(coef), min(12, len(coef)))
    selected = coef.loc[coef.abs().nlargest(n).index].sort_values()
    fig, ax = plt.subplots(figsize=(8, max(3, .35*n)))
    ax.barh(selected.index, selected, color=np.where(selected >= 0, "#308577", "#ac564c"))
    ax.axvline(0, color="gray", lw=.8)
    ax.set_xlabel("Изменение оценочной цены, ₹")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    base_categories = []
    for name in CATEGORICAL:
        column = CATEGORICAL.index(name)
        encoder = features.named_transformers_["cat"][-1]
        base_categories.append(f"{name} = {encoder.categories_[column][0]}")
    seats_encoder = features.named_transformers_["seats"][-1]
    base_categories.append(f"seats = {seats_encoder.categories_[0][0]:g}")
    st.caption("Базовые категории · " + " · ".join(base_categories))
