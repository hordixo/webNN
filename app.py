import streamlit as st
from PIL import Image, UnidentifiedImageError
from model import load_model, predict, CLASS_NAMES, UA_NAMES

st.set_page_config(page_title="Characters Classifier")


@st.cache_resource
def get_model():
    return load_model()


st.title("EfficientNetV2B0 - Класифікація персонажів Marvel")
st.write("Завантажте картинку персонажа для класифікації за допомогою власної моделі")

with st.spinner("Завантаження моделі..."):
    model = get_model()

top_k = st.slider("Кількість варіантів (to-k)", 1, len(CLASS_NAMES), 3)
threshold = st.slider("Поріг упевненості (%)", 0, 100, 40)

uploaded_file = st.file_uploader("Завантажте JPG або PNG")

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Завантажене зображення", width="stretch")

        if st.button("Розпізнати", type="primary"):
            with st.spinner("Виконується класифікація..."):
                preds = predict(model, image, top=top_k)

            st.subheader("Результати:")
            if preds[0][2] * 100 < threshold:
                st.warning(f"Упевненість нижча за поріг {threshold}% - можливо, це інший персонаж.")

            for _, label, prob in preds:
                st.write(f"{label} – {prob*100:.2f}%")
                st.progress(float(prob))

    except (UnidentifiedImageError, OSError):
        st.error("Некоректний файл! Завантажте коректне зображення у форматі JPG або PNG.")