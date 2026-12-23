# Project: Melanoma Detective
# File: src/streamlit_app.py
# Author: Bernadette Burks
# Updated: 12-22-2026

from pathlib import Path
import streamlit as st

# The custom HTML application contains all four views and handles navigation
# inside one iframe, avoiding blocked top-level navigation from the iframe.
html_path = Path(__file__).resolve().parent.parent / "templates" / "index.html"
st.iframe(html_path, height=800, width="stretch")
