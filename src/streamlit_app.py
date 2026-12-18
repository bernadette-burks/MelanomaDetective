import os
import sys
from pathlib import Path

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, root_dir)

import streamlit as st
import streamlit.components.v1 as components

# HTML Import
html_path = Path(__file__).parent / "templates" / "index.html"
with open(html_path, "r", encoding="utf-8") as f:
    html_content = f.read()

# Render in Streamlit
components.html(html_content, height=600, scrolling=True)

from PIL import Image
import torch

from src.model_prediction import predict_image
from src.model_training import SimpleCNN

# Page title
st.title("Melanoma Detective - Skin Lesion Classification")

# Upload image
uploaded_file = st.file_uploader(
    "Upload a skin lesion image",
    type=["jpg", "jpeg", "png"]
)

# If image uploaded
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image")

    # Load model
    model = SimpleCNN()

    model.load_state_dict(
        torch.load(
            Path(__file__).parent / "models" / "melanoma_cnn_model.pth",
            map_location="cpu"
        )
    )

    # Run prediction
    prediction = predict_image(model, image, device="cpu")

    # Display result
    st.subheader(f"Prediction: {prediction}")
