"""
Script to generate Jupyter notebooks for SmartCrop AI.
"""

import json
from pathlib import Path

NOTEBOOKS_DIR = Path(__file__).resolve().parent

def make_cell(cell_type: str, source: str, execution_count=None, outputs=None):
    cell = {
        "cell_type": cell_type,
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }
    if cell_type == "code":
        cell["execution_count"] = execution_count
        cell["outputs"] = outputs or []
    return cell

def create_nb(cells):
    return {
        "cells": cells,
        "metadata": {
            "language_info": {
                "name": "python",
                "version": "3.14.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

# 1. 01_crop_recommendation_eda.ipynb
cells_eda = [
    make_cell("markdown", "# 01 — Crop Recommendation & Yield EDA\nExploratory Data Analysis for Crop Recommendation and Yield Datasets."),
    make_cell("code", """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Datasets
rec_df = pd.read_csv('../data/Crop_recommendation.csv')
yield_df = pd.read_csv('../data/crop_yield.csv')

print("Recommendation shape:", rec_df.shape)
print("Yield shape:", yield_df.shape)
"""),
    make_cell("markdown", "## Classification Dataset Analysis"),
    make_cell("code", """rec_df.info()
print(rec_df.describe())
print(rec_df['label'].value_counts())
"""),
    make_cell("markdown", "### Feature Distributions"),
    make_cell("code", """fig, axes = plt.subplots(3, 3, figsize=(15, 12))
features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
for idx, col in enumerate(features):
    ax = axes[idx // 3, idx % 3]
    sns.histplot(rec_df[col], kde=True, ax=ax, color='teal')
    ax.set_title(f'Distribution of {col}')
plt.tight_layout()
plt.show()
"""),
    make_cell("markdown", "### Correlation Matrix"),
    make_cell("code", """plt.figure(figsize=(10, 8))
numeric_rec = rec_df.select_dtypes(include=[np.number])
sns.heatmap(numeric_rec.corr(), annot=True, cmap='Blues', fmt='.2f')
plt.title('Crop Recommendation Correlation Matrix')
plt.show()
"""),
    make_cell("markdown", "## Yield Dataset Analysis"),
    make_cell("code", """yield_df.info()
print(yield_df.describe())
"""),
    make_cell("markdown", "### Crop-wise & State-wise Average Yield"),
    make_cell("code", """fig, ax = plt.subplots(figsize=(12, 6))
crop_avg = yield_df.groupby('Crop')['Yield'].mean().sort_values(ascending=False).head(15)
crop_avg.plot(kind='bar', color='forestgreen', ax=ax)
ax.set_title('Top 15 Crops by Average Yield')
ax.set_ylabel('Average Yield')
plt.xticks(rotation=45)
plt.show()
"""),
    make_cell("markdown", "### Yearly Yield Trend"),
    make_cell("code", """yearly_trend = yield_df.groupby('Crop_Year')['Yield'].mean()
plt.figure(figsize=(10, 5))
yearly_trend.plot(kind='line', marker='o', color='darkorange')
plt.title('Yearly Average Crop Yield Trend')
plt.xlabel('Year')
plt.ylabel('Average Yield')
plt.grid(True)
plt.show()
""")
]

# 2. 02_crop_classification.ipynb
cells_clf = [
    make_cell("markdown", "# 02 — Crop Classification Model Benchmarking\nTrains and evaluates 5 classification models on common crops."),
    make_cell("code", """import sys
sys.path.append('..')
from src.models.train_classifier import train_and_evaluate_classifier

best_pipeline, metrics = train_and_evaluate_classifier()
"""),
    make_cell("code", """import pandas as pd
df_results = pd.DataFrame(metrics['model_metrics']).T
print(df_results[['accuracy', 'precision', 'recall', 'f1_score']])
"""),
    make_cell("code", """print("Best Model:", metrics['best_model'])
print("Feature Importances:", metrics['feature_importances'])
""")
]

# 3. 03_yield_prediction.ipynb
cells_reg = [
    make_cell("markdown", "# 03 — Yield Regression Model Benchmarking\nTrains and evaluates 5 regression models for yield prediction."),
    make_cell("code", """import sys
sys.path.append('..')
from src.models.train_regressor import train_and_evaluate_regressor

best_pipeline, metrics = train_and_evaluate_regressor()
"""),
    make_cell("code", """import pandas as pd
df_results = pd.DataFrame(metrics['model_metrics']).T
print(df_results[['r2', 'mae', 'rmse']])
"""),
    make_cell("code", """print("Best Regressor:", metrics['best_model'])
print("Test Performance:", metrics['test_performance'])
""")
]

def save_notebook(filename, cells):
    nb = create_nb(cells)
    path = NOTEBOOKS_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Generated {filename}")

if __name__ == "__main__":
    save_notebook("01_crop_recommendation_eda.ipynb", cells_eda)
    save_notebook("02_crop_classification.ipynb", cells_clf)
    save_notebook("03_yield_prediction.ipynb", cells_reg)
