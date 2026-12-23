# Project: Melanoma Detective
# File: src/streamlit_app.py
# Author: Bernadette Burks
# Updated: 12-22-2026

# Import necessary libraries
from pathlib import Path
import streamlit as st

# Resolve the project templates directory.
TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "templates"

# Select the requested HTML page from the parent Streamlit URL.
PAGES = {
    "home": "index.html",
    "about": "about.html",
    "source": "source.html",
    "info": "info.html",
}

page = st.query_params.get("page", "home")
if page not in PAGES:
    page = "home"

# Render only the custom HTML interface; no duplicate Streamlit widgets.
html_path = TEMPLATE_DIR / PAGES[page]
st.iframe(html_path, height=800, width="stretch")
