import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from skimage import exposure
from skimage.feature.texture import graycomatrix, graycoprops
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

st.title("Tuberculosis Lung Segmentation with Machine Learning")

st.markdown("""
This app segments lungs in chest X-ray images and predicts TB using Random Forest and SVM classifiers.
Model trained on [TBX11K Simplified](https://www.kaggle.com/datasets/vbookshelf/tbx11k-simplified).
""")


@st.cache_data
def extract_features(img):
    # Resize for consistency
    img = cv2.resize(img, (256, 256))
    # Histogram equalization
    img_eq = exposure.equalize_hist(img)
    # GLCM features
    glcm = graycomatrix(
        (img_eq * 255).astype(np.uint8), [1], [0], symmetric=True, normed=True
    )

    # Features to extract
    contrast = graycoprops(glcm, "contrast")[0, 0]
    dissimilarity = graycoprops(glcm, "dissimilarity")[0, 0]
    homogeneity = graycoprops(glcm, "homogeneity")[0, 0]
    energy = graycoprops(glcm, "energy")[0, 0]
    correlation = graycoprops(glcm, "correlation")[0, 0]
    asm = graycoprops(glcm, "ASM")[0, 0]

    # Simple stats
    mean = np.mean(img_eq)
    std = np.std(img_eq)
    return [contrast, dissimilarity, homogeneity, energy, correlation, asm, mean, std]


def load_labels_from_csv(csv_path):
    df = pd.read_csv(csv_path)
    # You can use 'target' column: 'tb' or 'no_tb'
    label_map = {}
    for _, row in df.iterrows():
        fname = row["fname"]

        target = (
            str(row["target"]) if "target" in row and row["target"] is not None else ""
        )
        target_clean = target.strip().lower()

        label = 1 if target_clean == "tb" else 0
        label_map[fname] = label
    return label_map


# @st.cache_data
# def load_sample_data(data_dir, mask_dir, n_samples=100):
#     # Load images and masks, extract features
#     X = []
#     y = []
#     for fname in os.listdir(data_dir)[:n_samples]:
#         img_path = os.path.join(data_dir, fname)
#         mask_path = os.path.join(mask_dir, fname)
#         img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#         mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
#         if img is None or mask is None:
#             continue
#         features = extract_features(img)
#         # Label: 1 if mask has significant lung pixels, else 0
#         lung_area = np.sum(mask > 128) / (mask.shape[0]*mask.shape[1])
#         label = 1 if lung_area > 0.1 else 0
#         X.append(features)
#         y.append(label)
#     return np.array(X), np.array(y)


# @st.cache_data
# def load_sample_data(data_dir, n_samples=128):
#     X = []
#     y = []
#     for fname in os.listdir(data_dir)[:n_samples]:
#         if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
#             continue
#         img_path = os.path.join(data_dir, fname)
#         img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#         if img is None:
#             continue
#         features = extract_features(img)
#         fname_lower = fname.lower()
#         label = 1 if "tb" in fname_lower or "tuberculosis" in fname_lower else 0
#         X.append(features)
#         y.append(label)
#     return np.array(X), np.array(y)


@st.cache_data
def load_sample_data(data_dir, label_map, n_samples=100):
    X = []
    y = []
    files = [
        f for f in os.listdir(data_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    for fname in files[:n_samples]:
        img_path = os.path.join(data_dir, fname)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None or fname not in label_map:
            continue
        features = extract_features(img)
        label = label_map[fname]
        X.append(features)
        y.append(label)
    return np.array(X), np.array(y)


st.sidebar.header("Model Training")
img_dir = st.sidebar.text_input(
    "Path to X-ray images",
    os.path.join(os.getcwd(), "data", "tbx11k-simplified/images"),
)
csv_path = os.path.join(img_dir, "..", "data.csv")
# mask_dir = st.sidebar.text_input("Path to lung masks", "data/tbx11k-simplified/mask")
n_samples = st.sidebar.slider("Number of samples to train", 50, 8000, 100)

if st.sidebar.button("Train Models"):
    st.info("Loading labels from CSV...")
    label_map = load_labels_from_csv(csv_path)

    st.info("Loading and extracting features...")
    X, y = load_sample_data(img_dir, label_map, n_samples)

    if len(X) == 0:
        st.error("No images found! Please check your data directory and file types.")
    elif len(set(y)) < 2:
        st.error(
            "Training data contains only one class. Please check your labeling or data directory."
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        st.success(f"Loaded {len(X_train)} training samples.")

        st.info("Training Random Forest...")
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        y_pred_rf = rf.predict(X_test)
        st.write("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
        st.text(classification_report(y_test, y_pred_rf))

        st.info("Training SVM...")
        svm = SVC(kernel="rbf", probability=True, random_state=42)
        svm.fit(X_train, y_train)
        y_pred_svm = svm.predict(X_test)
        st.write("SVM Accuracy:", accuracy_score(y_test, y_pred_svm))
        st.text(classification_report(y_test, y_pred_svm))

        st.session_state["rf"] = rf
        st.session_state["svm"] = svm

st.header("Segment & Predict TB from X-ray")
uploaded_file = st.file_uploader(
    "Upload a chest X-ray image", type=["png", "jpg", "jpeg"]
)


def simple_lung_segmentation(img):
    # Thresholding and morphological operations
    img = cv2.resize(img, (256, 256))

    blur = cv2.GaussianBlur(img, (5, 5), 0)

    # Apply otsu threshold method
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = np.ones((5, 5), np.uint8)
    closing = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # Largest connected component (lungs)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        closing, connectivity=8
    )
    lung_mask = np.zeros_like(img)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 5000:
            lung_mask[labels == i] = 255
    return lung_mask


if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("L")
    img_np = np.array(img)

    st.image(img, caption="Original X-ray", use_column_width=True)

    lung_mask = simple_lung_segmentation(img_np)
    st.image(lung_mask, caption="Lung Segmentation Mask", use_column_width=True)
    features = extract_features(img_np)
    rf = st.session_state.get("rf", None)
    svm = st.session_state.get("svm", None)
    if rf and svm:
        pred_rf = rf.predict([features])[0]
        pred_svm = svm.predict([features])[0]
        st.write(
            f"Random Forest TB Prediction: {'TB Detected' if pred_rf == 1 else 'Normal'}"
        )
        st.write(f"SVM TB Prediction: {'TB Detected' if pred_svm == 1 else 'Normal'}")
    else:
        st.warning("Please train the models first using the sidebar.")
