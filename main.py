import streamlit as st
import cv2
import os
import pickle
import joblib
import imutils
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input

# -----------------------------------
# Load Models
# -----------------------------------
@st.cache_resource
def load_models():
    models = {
        "covid": load_model('models/covid.h5'),
        "braintumor": load_model('models/braintumor.h5'),
        "alzheimer": load_model('models/alzheimer_model.h5'),
        "diabetes": pickle.load(open('models/diabetes.sav', 'rb')),
        "heart": pickle.load(open('models/heart_disease.pickle.dat', "rb")),
        "pneumonia": load_model('models/pneumonia_model.h5'),
        "breastcancer": joblib.load('models/cancer_model.pkl')
    }
    return models

models = load_models()

# -----------------------------------
# Utility Functions
# -----------------------------------
def preprocess_imgs(set_name, img_size):
    set_new = []
    for img in set_name:
        img = cv2.resize(img, dsize=img_size, interpolation=cv2.INTER_CUBIC)
        set_new.append(preprocess_input(img))
    return np.array(set_new)

def crop_imgs(set_name, add_pixels_value=0):
    set_new = []
    for img in set_name:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.erode(thresh, None, iterations=2)
        thresh = cv2.dilate(thresh, None, iterations=2)
        cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = imutils.grab_contours(cnts)
        c = max(cnts, key=cv2.contourArea)
        extLeft = tuple(c[c[:, :, 0].argmin()][0])
        extRight = tuple(c[c[:, :, 0].argmax()][0])
        extTop = tuple(c[c[:, :, 1].argmin()][0])
        extBot = tuple(c[c[:, :, 1].argmax()][0])
        new_img = img[extTop[1]:extBot[1], extLeft[0]:extRight[0]].copy()
        set_new.append(new_img)
    return np.array(set_new)

# -----------------------------------
# Streamlit UI
# -----------------------------------
st.set_page_config(page_title="HealthCure Diagnostic App", layout="wide")
st.title("🩺 HealthCure Diagnostic App")
st.sidebar.header("Select a Test")

app_mode = st.sidebar.selectbox(
    "Choose a Diagnosis",
    ["Home", "COVID-19", "Brain Tumor", "Alzheimer", "Diabetes", "Pneumonia", "Breast Cancer", "Heart Disease"]
)

# -----------------------------------
# Home Page
# -----------------------------------
if app_mode == "Home":
    st.markdown("""
    ### Welcome to HealthCure 🧬  
    Upload your medical data or images and get AI-powered diagnostic predictions.  
    Choose a test from the sidebar to begin.
    """)

# -----------------------------------
# COVID-19
# -----------------------------------
elif app_mode == "COVID-19":
    st.header("COVID-19 Detection using Chest X-Ray")
    file = st.file_uploader("Upload Chest X-ray Image", type=["jpg", "png", "jpeg"])
    if file:
        file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        st.image(img, caption="Uploaded Image", use_container_width=True)
        img = cv2.resize(img, (224, 224))
        img = img.reshape(1, 224, 224, 3) / 255.0
        pred = models["covid"].predict(img)
        result = "COVID POSITIVE 😷" if pred > 0.5 else "COVID NEGATIVE ✅"
        st.success(f"Prediction: {result}")

# -----------------------------------
# Brain Tumor
# -----------------------------------
elif app_mode == "Brain Tumor":
    st.header("Brain Tumor Detection")
    file = st.file_uploader("Upload MRI Image", type=["jpg", "png", "jpeg"])
    if file:
        file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        st.image(img, caption="Uploaded MRI", use_container_width=True)
        img = crop_imgs([img])
        img = img.reshape(img.shape[1:])
        img = preprocess_imgs([img], (224, 224))
        pred = models["braintumor"].predict(img)
        result = "Tumor Detected 🧠⚠️" if pred > 0.5 else "No Tumor Detected ✅"
        st.success(f"Prediction: {result}")

# -----------------------------------
# Alzheimer
# -----------------------------------
elif app_mode == "Alzheimer":
    st.header("Alzheimer Detection")
    file = st.file_uploader("Upload Brain MRI", type=["jpg", "png", "jpeg"])
    if file:
        file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        st.image(img, caption="Uploaded Image", use_container_width=True)
        img = cv2.resize(img, (176, 176)).reshape(1, 176, 176, 3) / 255.0
        pred = models["alzheimer"].predict(img)
        stage = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"][np.argmax(pred)]
        st.success(f"Prediction: {stage}")

# -----------------------------------
# Diabetes
# -----------------------------------
elif app_mode == "Diabetes":
    st.header("Diabetes Prediction")
    pregnancies = st.number_input("Pregnancies", 0)
    glucose = st.number_input("Glucose Level", 0)
    bloodpressure = st.number_input("Blood Pressure", 0)
    skin = st.number_input("Skin Thickness", 0)
    insulin = st.number_input("Insulin", 0)
    bmi = st.number_input("BMI", 0.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0)
    age = st.number_input("Age", 0)
    if st.button("Predict"):
        pred = models["diabetes"].predict([[pregnancies, glucose, bloodpressure, skin, insulin, bmi, dpf, age]])[0]
        st.success("Diabetic 🩸" if pred == 1 else "Non-Diabetic ✅")

# -----------------------------------
# Pneumonia
# -----------------------------------
elif app_mode == "Pneumonia":
    st.header("Pneumonia Detection using X-Ray")
    file = st.file_uploader("Upload Chest X-ray Image", type=["jpg", "png", "jpeg"])
    if file:
        file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        st.image(img, caption="Uploaded Image", use_container_width=True)
        img = cv2.resize(img, (150, 150)).reshape(1, 150, 150, 3) / 255.0
        pred = models["pneumonia"].predict(img)
        result = "Pneumonia Detected 🫁⚠️" if pred > 0.5 else "Normal ✅"
        st.success(f"Prediction: {result}")

# -----------------------------------
# Breast Cancer
# -----------------------------------
elif app_mode == "Breast Cancer":
    st.header("Breast Cancer Prediction")
    cpm = st.number_input("Concave Points Mean")
    am = st.number_input("Area Mean")
    rm = st.number_input("Radius Mean")
    pm = st.number_input("Perimeter Mean")
    cm = st.number_input("Concavity Mean")
    if st.button("Predict"):
        pred = models["breastcancer"].predict(np.array([cpm, am, rm, pm, cm]).reshape(1, -1))[0]
        st.success("Malignant (Cancer Detected) ⚠️" if pred == 1 else "Benign (No Cancer) ✅")

# -----------------------------------
# Heart Disease
# -----------------------------------
elif app_mode == "Heart Disease":
    st.header("Heart Disease Prediction")
    nmv = st.number_input("Num Major Vessels", 0.0)
    tcp = st.number_input("Chest Pain Type", 0.0)
    eia = st.number_input("Exercise Induced Angina", 0.0)
    thal = st.number_input("Thalassemia", 0.0)
    op = st.number_input("Oldpeak", 0.0)
    mhra = st.number_input("Max Heart Rate", 0.0)
    age = st.number_input("Age", 0.0)
    if st.button("Predict"):
        pred = models["heart"].predict(np.array([nmv, tcp, eia, thal, op, mhra, age]).reshape(1, -1))[0]
        st.success("Heart Disease Detected ❤️⚠️" if pred == 1 else "No Heart Disease ✅")
