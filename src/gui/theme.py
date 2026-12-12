"""Streamlit Dark Theme color palette and minimal CSS."""

from __future__ import annotations

BG_MAIN = "#0E1117"
BG_SURFACE = "#262730"
TEXT_PRIMARY = "#FAFAFA"
TEXT_MUTED = "#A3A8B8"
BORDER_SUBTLE = "#31333F"
ACCENT_PRIMARY = "#FF4B4B"
ACCENT_PRIMARY_HOVER = "#FF2B2B"
ACCENT_SECONDARY = "#4DA6FF"

STREAMLIT_DARK_CSS = f"""
<style>
  *, *::before, *::after {{
    transition: none !important;
    animation: none !important;
  }}

  .stApp {{
    background-color: {BG_MAIN};
    color: {TEXT_PRIMARY};
  }}

  section[data-testid="stSidebar"] {{
    background-color: {BG_SURFACE};
    border-right: 1px solid {BORDER_SUBTLE};
  }}

  div[data-testid="stMetric"] {{
    background-color: {BG_SURFACE};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 6px;
    padding: 0.85rem 1rem;
  }}

  div[data-testid="stMetricLabel"] {{
    color: {TEXT_MUTED};
  }}

  div[data-testid="stMetricValue"] {{
    color: {TEXT_PRIMARY};
  }}

  .stButton > button[kind="primary"] {{
    background-color: {ACCENT_PRIMARY};
    border: 1px solid {ACCENT_PRIMARY};
    color: {TEXT_PRIMARY};
  }}

  .stButton > button[kind="primary"]:hover {{
    background-color: {ACCENT_PRIMARY_HOVER};
    border-color: {ACCENT_PRIMARY_HOVER};
  }}

  .stDownloadButton > button {{
    background-color: {BG_SURFACE};
    border: 1px solid {BORDER_SUBTLE};
    color: {TEXT_PRIMARY};
  }}

  .stDownloadButton > button:hover {{
    border-color: {ACCENT_PRIMARY};
    color: {ACCENT_PRIMARY};
  }}
</style>
"""
