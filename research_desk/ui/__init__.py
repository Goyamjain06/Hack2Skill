"""Streamlit user interface of Signal Desk.

``app.py`` only wires these modules together. Pure helpers (text summaries,
labels, the read-aloud widget's HTML) live in modules without Streamlit calls
so they can be unit-tested; each tab has its own small ``render`` module.
"""
