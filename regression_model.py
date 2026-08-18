"""
Linear Regression House Price Prediction Model
==============================================
This script implements a complete, end-to-end machine learning pipeline using 
a Linear Regression model to predict house prices. 

Sections:
1. Load Data
2. Preprocess & Exploratory Data Analysis (EDA)
3. Model Training
4. Coefficient Interpretation
5. Model Evaluation & Visualization
6. Summary of Findings
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Ensure the plots directory exists
os.makedirs('plots', exist_ok=True)

# Set visual styling for seaborn plots
sns.set_theme(style="whitegrid")

# ==============================================================================
# SECTION 1: LOAD DATA
# ==============================================================================
print("\n" + "="*80)
# SECTION HEADER: 1. LOAD DATA
print(" SECTION 1: LOAD DATA")
print("="*80)

# The dataset is a space-separated CSV representing housing characteristics.
# We map it to the 14 standard attributes of the Boston Housing dataset:
# CRIM: crime rate, ZN: residential land zoning, INDUS: non-retail business,
# CHAS: Charles River bounds, NOX: nitric oxides, RM: average rooms,
# AGE: owner-occupied pre-1940, DIS: employment distance, RAD: radial highway accessibility,
# TAX: property tax rate, PTRATIO: pupil-teacher ratio, B: proportion of blacks,
# LSTAT: % lower status population, MEDV: Median value of homes (Target variable, in $1000s).

file_path = "house Prediction Data Set.csv"
column_names = [
    'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 
    'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV'
]

# Load using sep=r'\s+' since data columns are separated by multiple spaces
df = pd.read_csv(file_path, sep=r'\s+', header=None, names=column_names)
print(f"Dataset successfully loaded from: {file_path}")
print(f"Dataset Shape: {df.shape[0]} samples, {df.shape[1]} columns")


# ==============================================================================
# SECTION 2: PREPROCESS & EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================================
print("\n" + "="*80)
# SECTION HEADER: 2. PREPROCESS & EXPLORATORY DATA ANALYSIS (EDA)
print(" SECTION 2: PREPROCESS & EXPLORATORY DATA ANALYSIS (EDA)")
print("="*80)

# 2.1 Inspection of Data Types & Missing Values
print("[1] Inspecting Data Types and Checking for Missing Values:")
print("-" * 50)
info_df = pd.DataFrame({
    'Data Type': df.dtypes,
    'Null Value Count': df.isnull().sum(),
    '% Null Values': (df.isnull().sum() / len(df)) * 100
})
print(info_df)
print("-" * 50)

# 2.2 Summary Statistics
print("\n[2] Computing Descriptive Summary Statistics:")
print("-" * 80)
print(df.describe().round(3).T)
print("-" * 80)

# 2.3 Correlation Matrix Heatmap
print("\n[3] Generating and Saving Correlation Heatmap...")
corr_matrix = df.corr()

plt.figure(figsize=(12, 10))
sns.heatmap(
    corr_matrix, 
    annot=True, 
    cmap='coolwarm', 
    fmt=".2f", 
    linewidths=0.5, 
    vmin=-1, 
    vmax=1,
    cbar_kws={'label': 'Correlation Coefficient'}
)
plt.title('Correlation Matrix of Housing Features & Target Variable (MEDV)', fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
heatmap_path = os.path.join('plots', 'correlation_heatmap.png')
plt.savefig(heatmap_path, dpi=300)
plt.close()
print(f"--> Correlation heatmap saved to: {heatmap_path}")

# 2.4 Preprocessing: Splitting Features/Target and Train/Test Split
# Target variable is MEDV (Median home value). Features are all other columns.
X = df.drop(columns=['MEDV'])
y = df['MEDV']

# Standard 80/20 train/test split. Random state is fixed to ensure reproducibility.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\n[4] Splitting Features & Target:")
print(f"  Training Set Features: {X_train.shape[0]} samples")
print(f"  Testing Set Features:  {X_test.shape[0]} samples")


# ==============================================================================
# SECTION 3: MODEL TRAINING
# ==============================================================================
print("\n" + "="*80)
# SECTION HEADER: 3. MODEL TRAINING
print(" SECTION 3: MODEL TRAINING")
print("="*80)

# We fit the scikit-learn Linear Regression model.
# The model computes predictions as: y = beta_0 + beta_1*x_1 + ... + beta_n*x_n
# where beta_0 is the intercept and beta_i are the coefficients.
print("Fitting Linear Regression model on training features...")
model = LinearRegression()
model.fit(X_train, y_train)
print("Model training completed successfully!")


# ==============================================================================
# SECTION 4: COEFFICIENT INTERPRETATION
# ==============================================================================
print("\n" + "="*80)
# SECTION HEADER: 4. COEFFICIENT INTERPRETATION
print(" SECTION 4: COEFFICIENT INTERPRETATION")
print("="*80)

intercept = model.intercept_
coefficients = model.coef_

print(f"Model Intercept (Beta_0): {intercept:.4f}")
print("This indicates a baseline price of ${:.2f} if all feature values were zero.\n".format(intercept * 1000.0))

# Descriptions dictionary to map acronyms to readable terms
feature_descriptions = {
    'CRIM': 'per capita crime rate by town',
    'ZN': 'proportion of residential land zoned for large lots',
    'INDUS': 'proportion of non-retail business acres per town',
    'CHAS': 'Charles River dummy variable (1 if tract bounds river, 0 otherwise)',
    'NOX': 'nitric oxides concentration (parts per 10 million)',
    'RM': 'average number of rooms per dwelling',
    'AGE': 'proportion of owner-occupied units built prior to 1940',
    'DIS': 'weighted distances to five Boston employment centres',
    'RAD': 'index of accessibility to radial highways',
    'TAX': 'full-value property-tax rate per $10,000',
    'PTRATIO': 'pupil-teacher ratio by town',
    'B': 'index tracking proportion of Black residents',
    'LSTAT': 'percentage of lower status of the population'
}

coef_summary = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': coefficients,
    'Absolute Coeff': np.abs(coefficients)
})
# Sort features by absolute coefficient size to show the magnitude of raw influence
coef_summary = coef_summary.sort_values(by='Absolute Coeff', ascending=False)

print(f"{'Feature':<8} | {'Coefficient':<12} | {'Physical Interpretation'}")
print("-" * 100)

for idx, row in coef_summary.iterrows():
    feat = row['Feature']
    coef = row['Coefficient']
    desc = feature_descriptions.get(feat, feat)
    
    direction = "increase" if coef > 0 else "decrease"
    abs_val = abs(coef * 1000.0) # MEDV is in thousands
    
    # Specific wording for CHAS river bounds variable
    if feat == 'CHAS':
        interpretation = f"Properties tract-bounding the Charles River are valued ${abs_val:,.2f} HIGHER on average."
    else:
        interpretation = f"For each unit increase in {feat}, the predicted price is expected to {direction} by ${abs_val:,.2f} on average, holding other variables constant."
        
    print(f"{feat:<8} | {coef:<+12.4f} | {interpretation}")
print("-" * 100)


# ==============================================================================
# SECTION 5: MODEL EVALUATION & VISUALIZATION
# ==============================================================================
print("\n" + "="*80)
# SECTION HEADER: 5. MODEL EVALUATION & VISUALIZATION
print(" SECTION 5: MODEL EVALUATION & VISUALIZATION")
print("="*80)

# Evaluate on training set
y_train_pred = model.predict(X_train)
train_mse = mean_squared_error(y_train, y_train_pred)
train_rmse = np.sqrt(train_mse)
train_r2 = r2_score(y_train, y_train_pred)

# Evaluate on test set
y_test_pred = model.predict(X_test)
test_mse = mean_squared_error(y_test, y_test_pred)
test_rmse = np.sqrt(test_mse)
test_r2 = r2_score(y_test, y_test_pred)

print(f"{'Metric':<25} | {'Training Set':<15} | {'Testing Set':<15}")
print("-" * 61)
print(f"{'Mean Squared Error (MSE)':<25} | {train_mse:<15.4f} | {test_mse:<15.4f}")
print(f"{'Root Mean Squared Error (RMSE)':<25} | {train_rmse:<15.4f} | {test_rmse:<15.4f}")
print(f"{'R-squared (R2)':<25} | {train_r2:<15.4f} | {test_r2:<15.4f}")
print("-" * 61)

# Generate Diagnostic Plots
print("\nGenerating Diagnostic Plots...")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: Actual vs Predicted Scatter Plot
sns.scatterplot(x=y_test, y=y_test_pred, ax=axes[0], alpha=0.7, color='royalblue', edgecolor='k', s=70)
# Fit Line
min_val = min(y_test.min(), y_test_pred.min())
max_val = max(y_test.max(), y_test_pred.max())
axes[0].plot([min_val, max_val], [min_val, max_val], '--r', lw=2, label='Perfect Prediction (y=x)')
axes[0].set_xlabel('Actual Median House Price ($1000s)', fontsize=12)
axes[0].set_ylabel('Predicted Median House Price ($1000s)', fontsize=12)
axes[0].set_title('Actual vs. Predicted House Prices (Test Set)', fontsize=14, fontweight='bold')
axes[0].legend()

# Plot 2: Residual Plot
residuals = y_test - y_test_pred
sns.scatterplot(x=y_test_pred, y=residuals, ax=axes[1], alpha=0.7, color='seagreen', edgecolor='k', s=70)
axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
axes[1].set_xlabel('Predicted House Price ($1000s)', fontsize=12)
axes[1].set_ylabel('Residual Error ($1000s)', fontsize=12)
axes[1].set_title('Residuals vs. Predicted Prices (Test Set)', fontsize=14, fontweight='bold')

plt.tight_layout()
eval_plots_path = os.path.join('plots', 'evaluation_plots.png')
plt.savefig(eval_plots_path, dpi=300)
plt.close()
print(f"--> Diagnostic plots saved to: {eval_plots_path}")


# ==============================================================================
# SECTION 6: SUMMARY OF FINDINGS
# ==============================================================================
print("\n" + "="*80)
# SECTION HEADER: 6. SUMMARY OF FINDINGS
print(" SECTION 6: SUMMARY OF FINDINGS")
print("="*80)

print(f"""
Summary of House Price Regression Model Findings:
--------------------------------------------------
1. Model Fit:
   - The linear regression model explains {test_r2 * 100:.2f}% of the variance in unseen test data (R2 = {test_r2:.4f}).
   - The training set R2 is {train_r2:.4f}, demonstrating a good alignment and indicating the model is not severely overfitting.

2. Typical Error Margin:
   - Root Mean Squared Error (RMSE) on the test set is ${test_rmse * 1000:.2f}.
   - On average, the model's predictions deviate from the actual home price by roughly ${test_rmse:.2f} thousand dollars.

3. Key Predictive Factors:
   - RM (Rooms per Dwelling): Each additional room contributes about ${coefficients[5]*1000.0:+,.2f} to the predicted house price, making it one of the strongest positive indicators.
   - NOX (Nitric Oxide levels): An increase in air pollution has a substantial negative impact on predicted home values (-{abs(coefficients[4]):.2f} unit multiplier).
   - LSTAT (Lower Status Population percentage): A higher concentration of lower-status population in the neighborhood is associated with lower home prices (-${abs(coefficients[12]*1000.0):.2f} per 1% increase).
   - CHAS (Charles River dummy): Bounding the Charles river increases the predicted price by ${coefficients[3]*1000.0:,.2f} on average.

The results show that home values in this dataset are heavily governed by structural features (rooms per house), environmental qualities (pollution indexes), and socio-economic markers (pupil-teacher ratios, lower income status percentages).
==================================================
""")
