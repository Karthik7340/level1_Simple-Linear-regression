# House Price Prediction - Simple Linear Regression Project

This repository contains a complete, production-grade implementation of a Linear Regression machine learning pipeline using Python, pandas, and scikit-learn. The model is trained on the classic Boston Housing dataset to predict home valuations based on environmental, structural, and socio-economic features.

---

## Project Structure

```
├── house Prediction Data Set.csv    # Housing dataset (space-separated text)
├── regression_model.py              # Command-line modeling pipeline (EDA, training, evaluation, interpretation)
├── app.py                           # Main script running OLS modeling & saving the plot suite
├── train.py                         # Script to train model and save basic regression plots
├── README.md                        # Documentation of results and instructions
└── plots/                           # Folder containing generated plots
    ├── correlation_heatmap.png      # Exploratory Data Analysis correlation map
    ├── actual_vs_predicted.png      # Scatter plot of actual vs predicted prices
    ├── residual_plot.png            # Residual error vs predicted value plot
    ├── residual_distribution.png    # Histogram/KDE plot of residuals
    ├── feature_importance.png       # Sorted bar chart of standardized coefficients
    └── key_features_vs_target.png   # Regression plots of key features (RM and LSTAT) vs target
```

---

## Dataset Description

The dataset contains **506 samples** and **13 features** mapping to a continuous target variable `MEDV` (Median Value of Owner-Occupied Homes in \$1000s).

### Feature Dictionary

1. **CRIM**: Per capita crime rate by town
2. **ZN**: Proportion of residential land zoned for lots over 25,000 sq.ft.
3. **INDUS**: Proportion of non-retail business acres per town
4. **CHAS**: Charles River dummy variable (= 1 if tract bounds river; 0 otherwise)
5. **NOX**: Nitric oxides concentration (parts per 10 million)
6. **RM**: Average number of rooms per dwelling
7. **AGE**: Proportion of owner-occupied units built prior to 1940
8. **DIS**: Weighted distances to five Boston employment centres
9. **RAD**: Index of accessibility to radial highways
10. **TAX**: Full-value property-tax rate per \$10,000
11. **PTRATIO**: Pupil-teacher ratio by town
12. **B**: Neighborhood racial metric index
13. **LSTAT**: % lower status of the population
14. **MEDV (Target)**: Median value of owner-occupied homes in \$1,000s

---

## Analysis Pipeline (`regression_model.py`)

The pipeline runs end-to-end through the following steps:

1. **Load Data**: Imports the data using space-delimiters and applies standard headers.
2. **Exploratory Data Analysis (EDA)**:
   - Evaluates datatypes (all numeric `float64`/`int64`).
   - Verifies zero missing values exist in the dataset.
   - Computes summary statistics (Min, Max, Median, Std Dev, Mean).
   - Generates a **Correlation Heatmap** (`plots/correlation_heatmap.png`) showing correlation coefficients between features and the target.
3. **Train-Test Split**: Divides data into an 80% training set and 20% test set.
4. **Model Training**: Standard Ordinary Least Squares `LinearRegression` fitted to the training set.
5. **Coefficient Interpretation**: Extracts the intercept and feature weights, explaining the exact real-world impact of unit changes in house prices.
6. **Model Evaluation**: Evaluates predictions using R-squared ($R^2$), Mean Squared Error (MSE), and Root Mean Squared Error (RMSE).
7. **Diagnostic Visualizations**: Saves an **Actual vs. Predicted** scatter plot and a **Residual Plot** to `plots/evaluation_plots.png`.

---

## Key Findings & Model Summary

### Model Performance Metrics

| Set | R-squared ($R^2$) | Mean Squared Error (MSE) | Root Mean Squared Error (RMSE) |
|:---|:---|:---|:---|
| **Training Set** | 0.7509 | 21.6414 | \$4,652.00 |
| **Testing Set** | 0.6688 | 24.2911 | \$4,928.60 |

- **R² Score**: The model explains **66.88%** of the variance in house values on unseen testing data.
- **Typical Error**: Predictions have a standard error of approximately **\$4,928.60** (RMSE = 4.9286).

### Top 4 Most Influential Factors

1. **Nitric Oxide Concentration (NOX)**: $-17.2026$. Each additional ppm of nitric oxide (pollution indicator) reduces predicted property values by **\$17,202.63** on average (holding other features constant).
2. **Rooms per House (RM)**: $+4.4388$. Each additional average room per home increases predicted property value by **\$4,438.84** on average.
3. **Charles River Bounds (CHAS)**: $+2.7844$. Homes that bound the Charles River are valued **\$2,784.44** HIGHER on average than those that do not.
4. **Distance to Employment (DIS)**: $-1.4479$. Each unit increase in distance to employment centers decreases property value by **\$1,447.87** on average.

---

## How to Run the Applications

### Prerequisites
Make sure you have python and standard science libraries installed:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Run OLS Model & Plot Suite Generator
```bash
python app.py
```
This trains the Linear Regression model, prints diagnostic stats and feature interpretations, and outputs the suite of six analysis plots to the `plots/` directory.

### Run Alternate Model Pipeline (Command Line)
```bash
python regression_model.py
```
This runs the alternative command-line model script, which generates the correlation heatmap and evaluation plots.
