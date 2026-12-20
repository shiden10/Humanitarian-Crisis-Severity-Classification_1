# Humanitarian Crisis Severity Classification Using Machine Learning

**Project Geneva | Humanitarian Data Science & Explainable AI**

## Project Overview

A machine learning research prototype designed to classify humanitarian crisis severity using indicators from the INFORM Severity Index. The project combines statistical analysis, machine learning, explainable AI and interactive visualization.

## Objectives

- Analyse humanitarian crisis indicators.
- Understand the geographical distribution of crises.
- Classify humanitarian crisis severity.
- Compare machine learning algorithms.
- Prioritize critical crisis detection.
- Improve model transparency using Explainable AI.
- Develop an interactive severity assessment application.

## Dataset

- Source: INFORM Severity Index
- Original dataset: 246 rows and 26 columns
- Cleaned dataset: 244 rows and 22 columns
- Training observations: 196
- Testing observations: 48
- Input features: 6
- Severity classes: 4

## Humanitarian Indicators

- Geographical Impact
- Human Impact
- People in need
- Concentration of conditions
- Society and safety
- Operating environment

## Severity Classes

- Low
- Medium
- High
- Very High

## Machine Learning Algorithms

- Logistic Regression
- Support Vector Machine (SVM)
- Decision Tree Classifier
- Random Forest Classifier

## Model Performance

Five-fold group-based cross-validation results:

| Model | Accuracy | Macro F1 | Very High Recall |
|---|---:|---:|---:|
| Logistic Regression | 84.55% | 81.04% | 91.67% |
| SVM | 83.66% | 81.80% | 95.83% |
| Decision Tree | 77.47% | 76.52% | 83.33% |
| Random Forest | 83.13% | 81.96% | 91.67% |

## Final Model Selection

Support Vector Machine was selected because it achieved the highest Very High severity recall during cross-validation, prioritizing critical crisis detection.

### Independent Test Evaluation

| Metric | Result |
|---|---:|
| Accuracy | 91.67% |
| Macro F1 Score | 90.40% |
| Very High Severity Recall | 100% |
| Correct Predictions | 44/48 |
| Misclassifications | 4/48 |

Group-based validation was implemented to prevent the same crisis groups from appearing across training and evaluation partitions.

## Explainable AI (XAI)

The project incorporates model-agnostic explainability techniques to improve transparency and interpretability.

### Implemented Techniques

- Permutation Feature Importance
- SHAP Kernel Explainer
- Local SHAP Waterfall Plot
- Class-specific SHAP Beeswarm Plot
- Global SHAP Feature Importance

### Global SHAP Results

| Humanitarian Indicator | Mean Absolute SHAP |
|---|---:|
| Human Impact | 0.253612 |
| People in need | 0.252052 |
| Concentration of conditions | 0.200845 |
| Operating environment | 0.194517 |
| Society and safety | 0.171393 |
| Geographical Impact | 0.103708 |

Human Impact and People in need demonstrated the highest average SHAP contributions across the evaluated observations and class outputs.

## Streamlit Application

The interactive application provides:

- Six adjustable humanitarian indicators
- Dynamic severity classification
- Individual SHAP prediction explanations
- Global feature importance visualization
- Comparative model performance
- Confusion matrix visualization
- Downloadable assessment reports

All four severity classes were successfully tested for prediction and local explanation functionality.

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- SHAP
- Altair
- Jupyter Notebook
- Visual Studio Code
- Streamlit
- Git and GitHub

## Installation and Execution

From the project root directory, install the required dependencies:

`python -m pip install -r requirements.txt`

Launch the application:

`python -m streamlit run Streamlit/app.py`

Open the application in your browser:

`http://localhost:8501`

## Limitations

- The model uses existing INFORM humanitarian indicators to classify severity rather than forecast future crises.
- Input indicators are components of the severity assessment framework.
- SHAP values explain model behaviour, not causal relationships or calibrated probabilities.
- Evaluation is limited to the available dataset.
- The application is a research prototype and is not intended for independent operational humanitarian decision-making.

## Project Status

- [x] Data Collection
- [x] Data Understanding
- [x] Data Preprocessing
- [x] Exploratory Data Analysis
- [x] Feature Engineering
- [x] Model Training
- [x] Model Evaluation
- [x] Model Selection
- [x] Explainable AI
- [x] Application Development
- [x] Local Streamlit Execution
- [x] Four-Class Functionality Testing
- [x] Dependency Validation

## Author

**Shiden Binto**

Project Geneva — Humanitarian Data Science & Explainable AI

**Project Status: Completed Version 1.0 — Local Research Prototype**
