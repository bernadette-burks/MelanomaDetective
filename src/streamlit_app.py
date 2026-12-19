# Project: Melanoma Detective
# File: src/streamlit_app.py
# Author: Bernadette Burks
# Updated: 12-18-2026

# Import necessary libraries
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
import torch
from src.model_prediction import predict_image
from src.model_training import SimpleCNN

### Front End Rendering

# Establish the project root up 2 levels
ROOT_DIR = Path(__file__).resolve().parent.parent

# Point to templates/index.html file
html_path = ROOT_DIR / "templates" / "index.html"

# Read and render the HTML
html_content = html_path.read_text(encoding="utf-8")
components.html(html_content, height=600)

# Load page title in Streamlit
st.title("Melanoma Detective - Skin Lesion Classification")

# Load image processing widget
uploaded_file = st.file_uploader(
    "Upload a skin lesion image",
    type=["jpg", "jpeg", "png"]
)

### Upload Confirmation and Display
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image")

    ### Model Render

    # Load model function
    model = SimpleCNN()
    # Load model weights from the saved state dictionary
    model.load_state_dict(
        torch.load(
            Path(__file__).parent / "models" / "melanoma_cnn_model.pth",
            map_location="cpu"
        )
    )

    # Run prediction
    prediction = predict_image(model, image, device="cpu")

    # Display result as string where 0=benign and 1=malignant
    if prediction == 0:
        prediction = "Benign"
    else:
        prediction = "Malignant"
    st.subheader(f"Prediction: {prediction}")
else:
    st.warning("Please upload a valid image file.")
