# Project: Melanoma Detective
# File: src/streamlit_app.py
# Author: Bernadette Burks
# Updated: 12-30-2026

from base64 import b64decode
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

try:
    from .model_prediction import load_model, predict_image
except ImportError:
    from model_prediction import load_model, predict_image

import streamlit.components.v1 as components


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = PROJECT_ROOT / "templates"

# The HTML workspace remains the visible interface. The custom-component
# bridge sends only the cropped image to this Python process for inference.
melanoma_workspace = components.declare_component(
    "melanoma_detective_workspace",
    path=str(TEMPLATES_DIR),
)


@st.cache_resource
def get_model():
    """Load the Safetensors model once per Streamlit server process."""
    return load_model()


def analyze_image_payload(payload):
    """Decode and classify a cropped image submitted by the HTML workspace."""
    image_data = payload.get("image_data", "")
    if not isinstance(image_data, str) or "," not in image_data:
        raise ValueError("The crop could not be read. Please try again.")

    encoded_image = image_data.partition(",")[2]
    image_bytes = b64decode(encoded_image, validate=True)

    if not image_bytes or len(image_bytes) > 5_000_000:
        raise ValueError("The cropped image is too large. Please try again.")

    with Image.open(BytesIO(image_bytes)) as uploaded_image:
        uploaded_image.verify()

    with Image.open(BytesIO(image_bytes)) as uploaded_image:
        image = uploaded_image.convert("RGB")

    prediction = predict_image(get_model(), image)
    label = "Benign (0)" if prediction == 0 else "Malignant (1)"
    return (
        f"Model prediction · {label} — Educational use only. "
        "This result is not a medical diagnosis."
    )


if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "last_request_id" not in st.session_state:
    st.session_state.last_request_id = None

# Keep the component's browser-side value in session state so Streamlit reruns
# do not process the same image submission more than once.
component_value = melanoma_workspace(
    analysis_result=st.session_state.analysis_result,
    key="melanoma_detective_workspace",
)

if (
    isinstance(component_value, dict)
    and component_value.get("request_id")
    and component_value.get("request_id") != st.session_state.last_request_id
):
    request_id = component_value["request_id"]
    st.session_state.last_request_id = request_id
    st.session_state.analysis_result = "Analyzing crop…"

    try:
        st.session_state.analysis_result = analyze_image_payload(component_value)
    except Exception:
        # Avoid exposing server paths or internal exception details in the UI.
        st.session_state.analysis_result = (
            "Analysis unavailable. Please try another JPG or PNG image."
        )

    st.rerun()


# Title and page configuration
st.set_page_config(page_title="Melanoma Detective | Skin Lesion Classifier", page_icon=":mag:", layout="wide")
