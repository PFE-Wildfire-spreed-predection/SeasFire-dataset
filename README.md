# SeasFire-dataset

Wildfire spread dataset and model code used in the final project for predicting fire propagation. This repository contains dataset preparation scripts, model definitions, notebooks and an interactive Streamlit interface for visualizing samples and predictions.

Quick overview
- Purpose: prepare and explore a dataset for wildfire spread prediction and provide segmentation & velocity/direction models.
- Primary artifacts:
  - `src/` — core library (models, metrics, utils, plotting).
  - `interface/` — small Streamlit interface and dataset loader (TFRecord).
  - `scripts/` — analysis and training notebooks (exploration).
  - `models/` — trained model blobs (should be moved to LFS or Releases; see SECURITY notes).
  - `tests/` — unit tests (some tests skip if TensorFlow is not installed).

Requirements & recommended environment
- Python 3.10+ recommended.
- Create a venv and install dev dependencies (example):
