<div align="center">
  <img src="assets/project_banner.svg" alt="Water Quality Prediction and Analysis — Machine Learning for Water Quality Screening" width="100%" />

  <h1>Water Quality Prediction and Analysis</h1>
  <p><strong>VOIS AICTE AIML · Major Project · Batch 2 (2026–2027)</strong></p>
  <p>
    An end-to-end machine-learning study that explores water-quality measurements,
    compares classification models, and predicts the dataset's <code>Potability</code> label.
  </p>

  <p>
    <a href="https://colab.research.google.com/github/zeeshanalisk/Water-Quality-Prediction-and-Analysis/blob/main/Water_Quality_Prediction_and_Analysis.ipynb">
      <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" />
    </a>
    <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python 3.x" />
    <img src="https://img.shields.io/badge/Notebook-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white" alt="Google Colab" />
    <img src="https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn" />
    <img src="https://img.shields.io/badge/Project-AICTE%20%7C%20VOIS-253B80" alt="AICTE VOIS project" />
  </p>

  <p>
    <a href="#project-overview">Overview</a> ·
    <a href="#dataset-at-a-glance">Dataset</a> ·
    <a href="#methodology">Methodology</a> ·
    <a href="#model-results">Results</a> ·
    <a href="#run-the-project">Run the Project</a> ·
    <a href="#repository-structure">Files</a>
  </p>
</div>

<div align="center">
  <strong>Quick access:</strong>
  <a href="Water_Quality_Prediction_and_Analysis.ipynb">Notebook</a> ·
  <a href="water_potability.csv">Dataset</a> ·
  <a href="docs/VOIS_Major_Project_Presentation.pptx">Presentation</a> ·
  <a href="artifacts/water_quality_best_model.joblib">Saved model</a>
</div>

> **Important project note:** The assigned project title is **Water Quality Prediction and Analysis**. The dataset's target column is named `Potability`; this is the label being predicted, not the project title. A model prediction is an academic screening result only. It is **not** a laboratory test, regulatory certification, or proof that water is safe to drink.

---

## Project overview

Water quality is described by multiple physical and chemical measurements. This project uses the supplied water-potability dataset to examine those measurements, address missing data, visualize patterns, and compare machine-learning classifiers for predicting the binary `Potability` label.

The work follows the project brief's intended flow: **explore and clean → visualize → prepare and train → evaluate and test → save the selected model**.

### Project goals

- Inspect the supplied dataset, its data types, missing values, duplicate rows, and target distribution.
- Visualize class balance, individual feature distributions, and relationships between numeric measurements.
- Build leakage-safe preprocessing and classification pipelines.
- Compare Logistic Regression, Decision Tree, and Random Forest using multiple classification metrics.
- Review confusion matrices and Decision Tree feature importance.
- Test a held-out sample and save the selected fitted pipeline for reproducibility.

### At a glance

<table>
  <tr>
    <td align="center"><strong>3,276</strong><br/><sub>Rows / water samples</sub></td>
    <td align="center"><strong>9</strong><br/><sub>Input measurements</sub></td>
    <td align="center"><strong>1</strong><br/><sub>Binary target</sub></td>
    <td align="center"><strong>3</strong><br/><sub>Models compared</sub></td>
  </tr>
  <tr>
    <td align="center"><strong>80 / 20</strong><br/><sub>Train / test split</sub></td>
    <td align="center"><strong>42</strong><br/><sub>Fixed random seed</sub></td>
    <td align="center"><strong>0</strong><br/><sub>Duplicate rows found</sub></td>
    <td align="center"><strong>1</strong><br/><sub>Saved selected pipeline</sub></td>
  </tr>
</table>

## Dataset at a glance

The repository includes the `water_potability.csv` file supplied for this project. It contains nine numeric input columns and one binary target column.

| Column | Role | Description |
|---|---|---|
| `ph` | Feature | pH measurement |
| `Hardness` | Feature | Water hardness measurement |
| `Solids` | Feature | Dissolved-solids measurement in the dataset |
| `Chloramines` | Feature | Chloramines measurement |
| `Sulfate` | Feature | Sulfate measurement |
| `Conductivity` | Feature | Conductivity measurement |
| `Organic_carbon` | Feature | Organic-carbon measurement |
| `Trihalomethanes` | Feature | Trihalomethanes measurement |
| `Turbidity` | Feature | Turbidity measurement |
| `Potability` | **Target** | `0` = non-potable; `1` = potable |

### Data-quality summary

| Check | Observed value |
|---|---:|
| Total rows | 3,276 |
| Total columns | 10 |
| Duplicate rows | 0 |
| Missing `ph` values | 491 (14.99%) |
| Missing `Sulfate` values | 781 (23.84%) |
| Missing `Trihalomethanes` values | 162 (4.95%) |
| Non-potable samples (`0`) | 1,998 (60.99%) |
| Potable samples (`1`) | 1,278 (39.01%) |

Missing values are handled with **median imputation inside each model pipeline**. This means the imputation medians are learned from the training data during fitting, rather than being calculated using the full dataset before the train/test split.

<details>
  <summary><strong>View dataset and class-balance visualization</strong></summary>
  <br/>
  <img src="outputs/data_quality_and_class_balance.png" alt="Missing values and Potability class distribution" width="90%" />
</details>

## Methodology

The notebook uses a stratified 80/20 train/test split with `random_state=42`. Stratification preserves approximately the same target-class proportions in both subsets.

```mermaid
flowchart TD
    A[Supplied water_potability.csv] --> B[Inspect columns and data quality]
    B --> C[Visualize class balance and features]
    C --> D[Stratified 80/20 train-test split]
    D --> E[Preprocessing pipelines]
    E --> F[Logistic Regression]
    E --> G[Decision Tree]
    E --> H[Random Forest]
    F --> I[Evaluate on held-out test set]
    G --> I
    H --> I
    I --> J[Compare metrics and confusion matrices]
    J --> K[Select by potable-class F1]
    K --> L[Save fitted pipeline and outputs]
```

### Preprocessing and model setup

| Component | Implementation |
|---|---|
| Data split | Stratified train/test split; 80% training and 20% testing |
| Reproducibility | `random_state=42` |
| Missing-value handling | `SimpleImputer(strategy="median")` inside each pipeline |
| Scaling | `StandardScaler` in the Logistic Regression pipeline |
| Class imbalance | `class_weight="balanced"` for all three classifiers |
| Logistic Regression | `max_iter=2000` |
| Decision Tree | Default tree configuration with fixed random state and class weights |
| Random Forest | 300 trees, fixed random state, `n_jobs=-1`, and class weights |

The test set is held out from model fitting and is used for the reported comparison. Scaling is included for Logistic Regression; tree-based models are not scaled.

### Evaluation metrics

The notebook reports accuracy, precision, recall, and F1-score for the **potable class (`Potability = 1`)**, along with macro F1, classification reports, and confusion matrices. This positive-class definition is important when comparing results on a dataset where the two target classes are not equally represented.

## Model results

These are the observed results from the notebook's fixed 80/20 stratified split (`random_state=42`). Values are rounded to three decimal places.

| Model | Accuracy | Precision (potable) | Recall (potable) | F1 (potable) | Macro F1 |
|---|---:|---:|---:|---:|---:|
| **Decision Tree** | 0.595 | 0.480 | 0.461 | **0.470** | 0.571 |
| Logistic Regression | 0.524 | 0.415 | **0.531** | 0.466 | 0.519 |
| Random Forest | **0.674** | **0.694** | 0.293 | 0.412 | **0.593** |

### Interpretation

- **Decision Tree** has the highest potable-class F1-score (`0.470`), so it is the selected model under the notebook's stated selection criterion.
- **Random Forest** has the highest overall accuracy (`0.674`) and potable-class precision (`0.694`), but its potable-class recall is lower (`0.293`).
- **Logistic Regression** has the highest potable-class recall (`0.531`) among these three baselines, while its accuracy is the lowest (`0.524`).
- No single metric tells the whole story. The precision/recall trade-off and confusion matrices should be considered together.

<details open>
  <summary><strong>Model comparison chart</strong></summary>
  <br/>
  <img src="outputs/model_metric_comparison.png" alt="Comparison of accuracy, precision, recall, and F1 metrics for the three models" width="90%" />
</details>

<details>
  <summary><strong>Confusion matrices</strong></summary>
  <br/>
  <img src="outputs/confusion_matrices.png" alt="Confusion matrices for Logistic Regression, Decision Tree, and Random Forest" width="90%" />
</details>

## Exploratory data analysis

The notebook generates visualizations before model fitting to support inspection of the dataset and its features.

<table>
  <tr>
    <td width="50%" align="center">
      <strong>Feature distributions</strong><br/>
      <img src="outputs/feature_distributions.png" alt="Distributions of the nine water quality features" width="100%" />
    </td>
    <td width="50%" align="center">
      <strong>Correlation matrix</strong><br/>
      <img src="outputs/correlation_matrix.png" alt="Correlation matrix of dataset measurements and Potability" width="100%" />
    </td>
  </tr>
</table>

## Feature importance

The selected Decision Tree pipeline exposes feature-importance scores. These indicate how the fitted tree used the input columns for its decisions on this dataset. They **do not show causation** and should not be interpreted as universal scientific rankings of water-quality factors.

| Feature | Decision Tree importance |
|---|---:|
| `ph` | 0.1455 |
| `Chloramines` | 0.1419 |
| `Sulfate` | 0.1173 |
| `Hardness` | 0.1166 |
| `Trihalomethanes` | 0.1110 |
| `Conductivity` | 0.1065 |
| `Turbidity` | 0.0947 |
| `Solids` | 0.0853 |
| `Organic_carbon` | 0.0812 |

<img src="outputs/decision_tree_feature_importance.png" alt="Decision Tree feature importance chart" width="85%" />

## Run the project

### First-time GitHub upload

The recommended repository name is **`Water-Quality-Prediction-and-Analysis`**. Create a new **public** repository under your GitHub account with that name. Since this project folder already contains its own `README.md` and `.gitignore`, create the GitHub repository without adding a second README, license, or `.gitignore` during setup.

From a terminal opened inside the extracted project folder, run:

```bash
git init
git add .
git commit -m "Add water quality prediction and analysis project"
git branch -M main
git remote add origin https://github.com/zeeshanalisk/Water-Quality-Prediction-and-Analysis.git
git push -u origin main
```

If you use a different GitHub username or repository name, update the remote URL and the **Open in Colab** badge URL near the top of this README. Alternatively, you can create the repository on GitHub and use **Add file → Upload files** to upload the contents of this project folder.

### Option 1 — Google Colab (recommended)

1. Upload this repository to GitHub, keeping the notebook and `water_potability.csv` in the repository root.
2. Open the notebook using the **Open in Colab** badge at the top of this README. The badge assumes the repository name is `Water-Quality-Prediction-and-Analysis` under `zeeshanalisk`; update the badge URL if you choose a different repository name or owner.
3. In Colab, run the notebook from the first cell.
4. When prompted, select the supplied `water_potability.csv` file from your computer.
5. Choose **Runtime → Run all** to execute the complete workflow.
6. After execution, inspect the generated `outputs/` and `artifacts/` folders in the Colab Files panel. Download any updated files you want to commit to GitHub.

### Option 2 — Run locally

Requirements: Python 3.x and the packages listed in `requirements.txt`.

```bash
# 1. Clone the repository
git clone https://github.com/zeeshanalisk/Water-Quality-Prediction-and-Analysis.git
cd Water-Quality-Prediction-and-Analysis

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start JupyterLab (install it first if it is not already available)
pip install jupyterlab
jupyter lab
```

Open `Water_Quality_Prediction_and_Analysis.ipynb` and run all cells. Keep `water_potability.csv` beside the notebook. The notebook writes regenerated charts and tables to `outputs/`, and the selected fitted pipeline and metadata to `artifacts/`.

### Predict with the saved model

The fitted pipeline includes the median imputer and classifier, so the same preprocessing steps are applied during prediction. Example using one row from the supplied CSV:

```python
import joblib
import pandas as pd

model = joblib.load("artifacts/water_quality_best_model.joblib")

# Demonstration only: use the input columns, not the Potability target.
data = pd.read_csv("water_potability.csv")
sample = data.drop(columns="Potability").head(1)
prediction = int(model.predict(sample)[0])

label = "Potable (1)" if prediction == 1 else "Non-potable (0)"
print("Predicted dataset label:", label)
```

> Only load model files from sources you trust. For reproducibility, run the notebook to regenerate the model using your installed package versions.

## Repository structure

```text
Water-Quality-Prediction-and-Analysis/
├── assets/
│   └── project_banner.svg
├── artifacts/
│   ├── model_metadata.json
│   └── water_quality_best_model.joblib
├── docs/
│   └── VOIS_Major_Project_Presentation.pptx
├── outputs/
│   ├── confusion_matrices.png
│   ├── correlation_matrix.png
│   ├── data_quality_and_class_balance.png
│   ├── decision_tree_feature_importance.png
│   ├── feature_distributions.png
│   ├── feature_importance.csv
│   ├── model_comparison.csv
│   ├── model_metric_comparison.png
│   ├── pipeline_code_screenshot.png
│   └── test_set_predictions.csv
├── .gitignore
├── README.md
├── requirements.txt
├── water_potability.csv
└── Water_Quality_Prediction_and_Analysis.ipynb
```

## Generated files

| Path | Description |
|---|---|
| `outputs/model_comparison.csv` | Test-set metrics for the three classifiers |
| `outputs/feature_importance.csv` | Selected Decision Tree feature-importance values |
| `outputs/test_set_predictions.csv` | Actual labels and predictions for the held-out test set |
| `outputs/*.png` | EDA charts, metric comparison, confusion matrices, and feature importance |
| `artifacts/water_quality_best_model.joblib` | Fitted Decision Tree preprocessing/model pipeline |
| `artifacts/model_metadata.json` | Model choice, split configuration, feature names, and warning |
| `docs/VOIS_Major_Project_Presentation.pptx` | Project presentation prepared using the VOIS template |

## Limitations and responsible use

1. **Not a safety test:** Model outputs do not establish that a water sample is safe to drink or compliant with any drinking-water standard.
2. **Dataset coverage:** The supplied dataset is finite and may not represent all locations, sources, seasons, or treatment conditions.
3. **Missing values:** Median imputation is a practical preprocessing choice, but it cannot recover the true missing measurements.
4. **Class imbalance:** The target classes are unevenly represented, so accuracy alone can hide weak detection of potable samples.
5. **Single hold-out evaluation:** The reported numbers come from one fixed train/test split. Cross-validation, external validation, and further tuning would be needed before considering operational use.
6. **Feature importance is not causality:** Tree feature-importance scores describe the fitted model, not the physical or chemical cause of potability.

**For real drinking-water decisions, use appropriate laboratory testing and qualified public-health guidance. Do not rely on this notebook or its saved model as a standalone decision tool.**

## Academic project information

- **Assigned project title:** Water Quality Prediction and Analysis
- **Programme:** VOIS AICTE AIML
- **Dataset target:** `Potability`
- **Notebook environment:** Google Colab compatible

---

<div align="center">
  <sub>Built as an academic machine-learning project · Reproducible baseline analysis · Responsible interpretation matters</sub>
</div>
