import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# Define target output directory for plots
os.makedirs('plots', exist_ok=True)

# 1. Load the dataset
print("="*60)
print("1. LOADING & PREPROCESSING DATASET")
print("="*60)

file_path = "house Prediction Data Set.csv"
column_names = [
    'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 
    'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV'
]

# Read space-separated values
df = pd.read_csv(file_path, sep=r'\s+', header=None, names=column_names)
print(f"Dataset successfully loaded. Shape: {df.shape[0]} rows, {df.shape[1]} columns.\n")

# Check for missing values
missing_values = df.isnull().sum()
print("Missing values per column:")
print(missing_values)
print("\nFirst 5 rows of the dataset:")
print(df.head())
print("-" * 60)

# 2. Train-Test Split
X = df.drop(columns=['MEDV'])
y = df['MEDV']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Data split into train and test sets:")
print(f"  Training set features shape: {X_train.shape}")
print(f"  Testing set features shape: {X_test.shape}\n")

# 3. Model Training
print("="*60)
print("2. TRAINING LINEAR REGRESSION MODEL")
print("="*60)

# We will train on the raw features so that coefficients are directly interpretable in original physical units.
model = LinearRegression()
model.fit(X_train, y_train)

# We will also train a model on standardized features to get standardized coefficients (feature importance comparison).
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model_scaled = LinearRegression()
model_scaled.fit(X_train_scaled, y_train)

print("Linear Regression model successfully trained.\n")

# 4. Evaluation
print("="*60)
print("3. MODEL EVALUATION")
print("="*60)

# Predictions
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Metrics
train_mse = mean_squared_error(y_train, y_train_pred)
train_rmse = np.sqrt(train_mse)
train_r2 = r2_score(y_train, y_train_pred)

test_mse = mean_squared_error(y_test, y_test_pred)
test_rmse = np.sqrt(test_mse)
test_r2 = r2_score(y_test, y_test_pred)

print(f"{'Metric':<15} | {'Training Set':<15} | {'Testing Set':<15}")
print("-" * 53)
print(f"{'MSE':<15} | {train_mse:<15.4f} | {test_mse:<15.4f}")
print(f"{'RMSE':<15} | {train_rmse:<15.4f} | {test_rmse:<15.4f}")
print(f"{'R-squared (R2)':<15} | {train_r2:<15.4f} | {test_r2:<15.4f}\n")

# Interpret metrics
print(f"Evaluation Summary:")
print(f"  - The model explains {test_r2*100:.2f}% of the variance in house prices on the unseen test set.")
print(f"  - The Root Mean Squared Error (RMSE) on the test set is ${test_rmse*1000:.2f} (since MEDV is in thousands of dollars).")
print("-" * 60)

# 5. Interpretation of Coefficients
print("="*60)
print("4. INTERPRETATION OF COEFFICIENTS")
print("="*60)

# Get raw coefficients and intercept
intercept = model.intercept_
coefficients = model.coef_

# Get scaled coefficients (Standardized)
std_coefficients = model_scaled.coef_

coef_df = pd.DataFrame({
    'Feature': X.columns,
    'Raw Coefficient': coefficients,
    'Standardized Coeff': std_coefficients
})

# Descriptions mapping for interpretation
descriptions = {
    'CRIM': "Per capita crime rate by town",
    'ZN': "Proportion of residential land zoned for lots over 25,000 sq.ft.",
    'INDUS': "Proportion of non-retail business acres per town",
    'CHAS': "Charles River dummy variable (= 1 if tract bounds river; 0 otherwise)",
    'NOX': "Nitric oxides concentration (parts per 10 million)",
    'RM': "Average number of rooms per dwelling",
    'AGE': "Proportion of owner-occupied units built prior to 1940",
    'DIS': "Weighted distances to five Boston employment centres",
    'RAD': "Index of accessibility to radial highways",
    'TAX': "Full-value property-tax rate per $10,000",
    'PTRATIO': "Pupil-teacher ratio by town",
    'B': "1000(Bk - 0.63)^2 where Bk is the proportion of blacks by town",
    'LSTAT': "% lower status of the population"
}

coef_df['Description'] = coef_df['Feature'].map(descriptions)
coef_df['Abs_Standardized'] = coef_df['Standardized Coeff'].abs()
coef_df = coef_df.sort_values(by='Abs_Standardized', ascending=False)

print(f"Model Intercept: {intercept:.4f} (Baseline price of ${intercept*1000:.2f} if all features were 0)\n")
print(f"{'Feature':<8} | {'Raw Coeff':<10} | {'Std Coeff':<10} | {'Interpretation'}")
print("-" * 100)

for idx, row in coef_df.iterrows():
    feat = row['Feature']
    raw_c = row['Raw Coefficient']
    std_c = row['Standardized Coeff']
    desc = row['Description']
    
    # Custom text based on feature name and sign of coefficient
    direction = "increases" if raw_c > 0 else "decreases"
    abs_raw = abs(raw_c)
    
    if feat == 'CHAS':
        interpretation_text = f"Properties tract-bounding the Charles River are valued ${abs_raw*1000:.2f} thousand HIGHER on average."
    elif feat == 'RM':
        interpretation_text = f"Each additional average room {direction} house price by ${abs_raw*1000:.2f} thousand."
    elif feat == 'PTRATIO':
        interpretation_text = f"Each 1-unit increase in the pupil-teacher ratio {direction} house price by ${abs_raw*1000:.2f} thousand."
    elif feat == 'NOX':
        interpretation_text = f"A 1-ppm increase in Nitric Oxides concentration {direction} house price by ${abs_raw*1000:.2f} thousand."
    else:
        interpretation_text = f"Each unit increase in {feat} {direction} house price by ${abs_raw*1000:.2f} thousand."
        
    print(f"{feat:<8} | {raw_c:<10.4f} | {std_c:<10.4f} | {interpretation_text}")

print("-" * 100)
print("Note: Standardized Coefficients indicate relative feature importance (magnitude shows strength, sign shows direction).\n")

# 6. Visualization
print("="*60)
print("5. VISUALIZING RESULTS")
print("="*60)

sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: Actual vs Predicted
sns.scatterplot(x=y_test, y=y_test_pred, ax=axes[0], alpha=0.7, color='b', edgecolor='w', s=80)
# Perfect prediction line
min_val = min(y_test.min(), y_test_pred.min())
max_val = max(y_test.max(), y_test_pred.max())
axes[0].plot([min_val, max_val], [min_val, max_val], '--r', lw=2, label='Perfect Fit')
axes[0].set_xlabel('Actual House Price ($1000s)', fontsize=12)
axes[0].set_ylabel('Predicted House Price ($1000s)', fontsize=12)
axes[0].set_title('Actual vs. Predicted House Prices (Test Set)', fontsize=14, fontweight='bold')
axes[0].legend()

# Plot 2: Residual Plot
residuals = y_test - y_test_pred
sns.scatterplot(x=y_test_pred, y=residuals, ax=axes[1], alpha=0.7, color='g', edgecolor='w', s=80)
axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
axes[1].set_xlabel('Predicted House Price ($1000s)', fontsize=12)
axes[1].set_ylabel('Residuals ($1000s)', fontsize=12)
axes[1].set_title('Residuals vs. Predicted Prices (Test Set)', fontsize=14, fontweight='bold')

plt.tight_layout()
plot_path = os.path.join('plots', 'regression_plots.png')
plt.savefig(plot_path, dpi=300)
print(f"Diagnostic plots successfully saved to: {os.path.abspath(plot_path)}")
print("="*60)
