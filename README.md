# 🏠 House Price Prediction (California Housing)

A machine learning project that predicts the **median house value** of California districts from 1990 census data (20,640 districts), built as an end-to-end **Scikit-learn pipeline**.

## Results (test set, 4,128 districts)
| Model | RMSE ($) | MAE ($) | R² |
|---|---|---|---|
| Linear Regression (baseline) | 66,803 | 48,966 | 0.658 |
| **Tuned Gradient Boosting** | **43,814** | **29,227** | **0.853** |

The tuned Gradient Boosting model has **34% lower RMSE** than the linear baseline.

## Workflow
1. **EDA:** distributions, geographic price map, correlation analysis
2. **Feature engineering:** rooms per household, bedrooms ratio, people per household
3. **Stratified train/test split (80/20)** on income bands
4. **Preprocessing pipeline:** median imputation, standard scaling, one-hot encoding (no data leakage)
5. **Model comparison with 5-fold CV:** Linear Regression, Ridge, Decision Tree, Random Forest, Gradient Boosting
6. **Hyperparameter tuning** with `RandomizedSearchCV`
7. **Evaluation:** RMSE, MAE, R², predicted vs actual plot, error distribution
8. **Permutation feature importance:** location and median income matter most
9. **Model saved with Joblib**, plus a prediction for a new district

## How to run
Open `House_Price_Prediction.ipynb` in **Google Colab** and click **Runtime → Run all**. The dataset loads automatically from a URL.

## Tech stack
Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · Joblib · Google Colab
