from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Cardio Analytics",
    page_icon="❤️",
    layout="wide"
)


@st.cache_resource
def load_classifier():
    return joblib.load(
        ROOT / "models" / "classifier.joblib"
    )


@st.cache_data
def load_metadata():
    with open(
        ROOT / "models" / "metadata.json",
        encoding="utf-8"
    ) as file:
        return json.load(file)


st.title("❤️ Cardio Analytics")

st.caption(
    "Демонстраційна система машинного навчання"
)

try:
    model = load_classifier()
    metadata = load_metadata()

except FileNotFoundError:
    st.error(
        "Модель не знайдено. "
        "Спочатку виконайте research.ipynb."
    )
    st.stop()


st.info(
    "Навчальний прототип. Не є медичним "
    "діагностичним інструментом."
)

st.write(
    "Обрана модель:",
    metadata["model_name"]
)

with st.form("clinical_form"):

    left, right = st.columns(2)

    with left:

        age = st.number_input(
            "Вік, років",
            min_value=1,
            max_value=120,
            value=55
        )

        sex = st.selectbox(
            "Стать",
            [0, 1],
            format_func=lambda x: {
                0: "Жіноча",
                1: "Чоловіча"
            }[x]
        )

        cp = st.selectbox(
            "Тип болю у грудях",
            [1, 2, 3, 4],
            format_func=lambda x: {
                1: "Типова стенокардія",
                2: "Атипова стенокардія",
                3: "Неангінозний біль",
                4: "Безсимптомний тип"
            }[x]
        )

        trestbps = st.number_input(
            "Тиск у стані спокою, мм рт. ст.",
            min_value=50,
            max_value=300,
            value=130
        )

        chol = st.number_input(
            "Холестерин, мг/дл",
            min_value=50,
            max_value=700,
            value=240
        )

        fbs = st.selectbox(
            "Глюкоза натще понад 120 мг/дл",
            [0, 1],
            format_func=lambda x: {
                0: "Ні",
                1: "Так"
            }[x]
        )

        restecg = st.selectbox(
            "Результат ЕКГ у спокої",
            [0, 1, 2],
            format_func=lambda x: {
                0: "Нормальний",
                1: "Аномалія ST-T",
                2: "Гіпертрофія лівого шлуночка"
            }[x]
        )

    with right:

        thalach = st.number_input(
            "Максимальна ЧСС",
            min_value=40,
            max_value=250,
            value=150
        )

        exang = st.selectbox(
            "Стенокардія при навантаженні",
            [0, 1],
            format_func=lambda x: {
                0: "Ні",
                1: "Так"
            }[x]
        )

        oldpeak = st.number_input(
            "Депресія сегмента ST",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1
        )

        slope = st.selectbox(
            "Нахил сегмента ST",
            [1, 2, 3],
            format_func=lambda x: {
                1: "Висхідний",
                2: "Горизонтальний",
                3: "Низхідний"
            }[x]
        )

        ca = st.selectbox(
            "Кількість великих судин",
            [0, 1, 2, 3]
        )

        thal = st.selectbox(
            "Результат дослідження Thal",
            [3, 6, 7],
            format_func=lambda x: {
                3: "Норма",
                6: "Фіксований дефект",
                7: "Оборотний дефект"
            }[x]
        )

    submitted = st.form_submit_button(
        "Виконати класифікацію",
        use_container_width=True
    )


if submitted:

    patient = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    patient = patient[
        metadata["feature_order"]
    ]

    prediction = int(
        model.predict(patient)[0]
    )

    score = float(
        model.predict_proba(patient)[0, 1]
    )

    st.subheader("Результат класифікації")

    if prediction == 1:

        st.warning(
            "Прогнозований клас: "
            "наявність захворювання (1)"
        )

    else:

        st.info(
            "Прогнозований клас: "
            "відсутність захворювання (0)"
        )

    st.metric(
        "Оцінка позитивного класу моделлю",
        f"{score * 100:.2f}%"
    )

    st.progress(score)

    st.caption(
        "Оцінка моделі не є клінічно "
        "підтвердженою ймовірністю захворювання. "
        "Негативний результат не виключає хворобу."
    )

    with st.expander("Введені показники"):
        st.dataframe(patient)