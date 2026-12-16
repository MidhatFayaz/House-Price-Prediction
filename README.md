# House Price Prediction

In this project I tried to predict house prices in California using the 1990 census housing dataset. Each row is a district (20,640 in total) with details like median income, house age, number of rooms, population and how close it is to the ocean. The target is the median house value of that district.

I did the whole thing in Google Colab using Python and scikit-learn.

## What I did

- Explored the data first: plotted the distributions, made a map of prices using latitude/longitude, and checked correlations. Income had the strongest link with price, and coastal areas were clearly more expensive.
- `total_bedrooms` had some missing values, so I filled them with the median.
- Added a few features of my own: rooms per household, bedrooms ratio and people per household. The raw totals depend on how big a district is, so the ratios made more sense.
- Split the data 80/20, stratified on income, so the test set has a similar income mix to the training set.
- Put all the preprocessing (imputing, scaling, one-hot encoding of `ocean_proximity`) in a pipeline, so the same steps run on the test data and on new inputs.
- Compared Linear Regression, Ridge, Decision Tree, Random Forest and Gradient Boosting with 5-fold cross-validation.
- Gradient Boosting gave the lowest error, so I tuned it with RandomizedSearchCV.
- Checked the final model on the test set and looked at which features mattered most.

## Results

On the test set (4,128 districts):

| Model | RMSE | MAE | R2 |
|---|---|---|---|
| Linear Regression | 66,803 | 48,966 | 0.66 |
| Gradient Boosting (tuned) | 43,814 | 29,227 | 0.85 |

The tuned model's error is about 34% lower than linear regression's. Location (latitude, longitude) and median income turned out to be the most important features.

One limitation: house values in this dataset are capped at 500,001, so the model can't predict anything above that.

## Running it

Open `House_Price_Prediction.ipynb` in Colab and run all cells. The dataset is loaded from a URL, so nothing needs to be uploaded.

Libraries used: pandas, numpy, matplotlib, seaborn, scikit-learn, joblib

## Things I'd like to try next

- XGBoost or LightGBM
- Adding distance to the coast or to big cities as a feature
- A small Streamlit app to enter values and get a predicted price
