# How to Build a Classification Model

This repository teaches the theory and practical workflow for building a classification model, from core metrics to a full project implementation.

The content is organized into chapter-style sections plus a practical end-to-end project based on the [data.org Financial Health Prediction Challenge](https://zindi.africa/competitions/dataorg-financial-health-prediction-challenge) on Zindi.

## Project Sections

- [1. F1 Score Explained](./1_f1_score_explained/) - Notes and an interactive demo for understanding the F1 score.
- [2. Exploratory Data Analysis](./2_exploratory_data_analysis/) - Interactive marimo notebook covering data cleaning, missing data analysis, statistical independence tests (Chi-Squared, Cramer's V), and feature correlation exploration with visualizations.
- [3. Practical Project](./practical_project/) - Notebooks and code for the full classification modeling workflow.
- [4. Data](./data/) - Data files used by the project.

## Getting Started

### Option 1 (recommended): `uv`

1. Install [`uv`](https://docs.astral.sh/uv/).
2. From the repository root, run:
   ```bash
   uv sync
   ```
3. Activate the environment if needed, then start exploring the notebooks and project folders.

### Option 2: `pip`

If you prefer `pip`, install dependencies from your own requirements setup or by using the dependencies defined in `pyproject.toml`.

## Project Status

This project is a work in progress and will continue to grow as new sections are added. So be sure to:
```bash
git pull origin main
```
weekly if you know what I mean 😄