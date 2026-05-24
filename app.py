import streamlit as st
import numpy as np
import cv2
import pickle
from PIL import Image

st.set_page_config(page_title="Cats vs Dogs SVM", layout="centered")

st.title("🐱🐶 Cats vs Dogs Classification using SVM")
st.write("Upload an image to classify it as Cat or Dog.")

with open("svm_model.pkl", "rb") as f:
    model = pickle.load(f)

uploaded_file = st.file_uploader("Upload Cat or Dog Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    img = np.array(image)
    img = cv2.resize(img, (64, 64))

    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    img_flattened = img.flatten().reshape(1, -1)

    prediction = model.predict(img_flattened)[0]
    probabilities = model.predict_proba(img_flattened)[0]

    if prediction == 0:
        label = "Cat 🐱"
    else:
        label = "Dog 🐶"

    confidence = max(probabilities) * 100

    st.success(f"Prediction: {label}")
    st.info(f"Confidence Score: {confidence:.2f}%")