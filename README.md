# telco-churn-prediction
Binary classification project to predict customer churn with data preprocessing, EDA, and model evaluation.

The dataset is the IBM Telco Customer Churn dataset (7,043 customers, 21 columns). Three models are compared: K-Nearest Neighbours, Logistic Regression and Random Forest, each with a baseline and a tuned setting.

## Notebook

All the work is in one notebook: [`notebooks/telco_churn_prediction.ipynb`](notebooks/telco_churn_prediction.ipynb)

1. **Setup**: clone the repo and import libraries
2. **Task 1: Exploratory Data Analysis**: data overview, cleaning, and churn by numeric and categorical features
3. **Task 2: Preprocessing and Modelling**: stratified split, preprocessing pipeline, baseline models, hyperparameter tuning with GridSearchCV, confusion matrices, ROC curves, feature importance and a SMOTE experiment for KNN
4. **Results comparison**: all baseline and tuned models compared on Accuracy, Precision, Recall, F1, ROC-AUC and PR-AUC, model selection on cross-validated F1, a train vs test overfitting check, a fairness check by senior citizen and gender, and the best model saved

## Project structure

```
data/                 WA_Fn-UseC_-Telco-Customer-Churn.csv
notebooks/            telco_churn_prediction.ipynb
reports/figures/      charts saved by the notebook
models/               best_random_forest.joblib (tuned Random Forest pipeline)
requirements.txt      Python dependencies
```

## How to run

**Google Colab**

1. Open `notebooks/telco_churn_prediction.ipynb` in Colab (File, Open notebook, GitHub tab, then paste this repo's URL).
2. Click Runtime, then Run all. The first cell clones this repo and moves into the `notebooks` folder, so the data and output paths work.

**Locally**

```bash
git clone https://github.com/Kee2475/telco-churn-prediction.git
cd telco-churn-prediction
pip install -r requirements.txt
cd notebooks
jupyter notebook telco_churn_prediction.ipynb
```

When running locally, the first cell skips the Colab clone step, so start Jupyter from the `notebooks` folder as shown above.

## Results

The tuned Random Forest (class_weight="balanced", max_depth=10, min_samples_leaf=10, n_estimators=400) is the final model. It has the best cross-validated F1 (0.637) and, on the test set, the best F1 (0.635), Recall (0.797), ROC-AUC (0.844) and PR-AUC (0.657). The full comparison table, overfitting check and fairness check are at the end of the notebook.

| Model (test set) | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Random Forest (tuned) | 0.757 | 0.528 | 0.797 | 0.635 | 0.844 | 0.657 |
| Logistic Regression (tuned) | 0.741 | 0.508 | 0.789 | 0.618 | 0.841 | 0.634 |
| KNN + SMOTE (tuned) | 0.720 | 0.483 | 0.791 | 0.600 | 0.821 | 0.599 |
| KNN (tuned) | 0.779 | 0.585 | 0.572 | 0.578 | 0.828 | 0.608 |
