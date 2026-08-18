import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Run in headless mode to avoid Tkinter GUI requirements
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# Ensure the plots directory exists
os.makedirs("plots", exist_ok=True)

# Set visual styling for seaborn plots
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16
})

# Feature Descriptions for Boston Housing Dataset
FEATURE_DESCRIPTIONS = {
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
    'B': "1000(Bk - 0.63)^2 where Bk is the proportion of Black residents",
    'LSTAT': "% lower status of the population"
}

def load_data(dataset_path="house Prediction Data Set.csv"):
    """Loads the dataset with fallback to synthetic data if the file is missing."""
    column_names = [
        'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 
        'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV'
    ]
    if os.path.exists(dataset_path):
        try:
            df = pd.read_csv(dataset_path, sep=r'\s+', header=None, names=column_names)
            print(f"[+] Successfully loaded dataset '{dataset_path}' ({df.shape[0]} rows, {df.shape[1]} columns).")
            return df
        except Exception as e:
            print(f"[!] Error reading dataset: {e}. Falling back to synthetic data.")
    else:
        print(f"[!] Dataset '{dataset_path}' not found. Falling back to synthetic data.")
    
    # Generate dummy data for fallback
    np.random.seed(42)
    dummy_data = np.random.randn(506, 14) * 10 + 50
    dummy_data[:, 3] = np.random.binomial(1, 0.1, 506) # CHAS
    dummy_data[:, 4] = np.random.uniform(0.3, 0.9, 506) # NOX
    dummy_data[:, 5] = np.random.uniform(3, 9, 506) # RM
    dummy_data[:, 12] = np.random.uniform(1, 40, 506) # LSTAT
    dummy_data[:, 13] = dummy_data[:, 5] * 5 - dummy_data[:, 12] * 0.5 + np.random.randn(506) * 2 # MEDV
    df = pd.DataFrame(dummy_data, columns=column_names)
    print(f"[+] Generated synthetic fallback dataset (shape: {df.shape}).")
    return df

def generate_plots(df, X_train, X_test, y_train, y_test, y_test_pred, model, model_scaled, X_cols):
    """Generates and saves the regression plots suite to the 'plots/' directory."""
    print("\n" + "="*50)
    print(" GENERATING REGRESSION PLOTS SUITE")
    print("="*50)
    
    # --- 1. Correlation Heatmap ---
    plt.figure(figsize=(11, 9))
    corr_matrix = df.corr()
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
    plt.title('Correlation Matrix of Housing Features & Target (MEDV)', fontweight='bold', pad=15)
    plt.tight_layout()
    path_corr = os.path.join('plots', 'correlation_heatmap.png')
    plt.savefig(path_corr, dpi=300)
    plt.close()
    print(f"[+] Saved: {path_corr}")

    # --- 2. Actual vs. Predicted Prices ---
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_test, y=y_test_pred, alpha=0.7, color='royalblue', edgecolor='k', s=60)
    min_val = min(y_test.min(), y_test_pred.min())
    max_val = max(y_test.max(), y_test_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], '--r', lw=2.5, label='Perfect Prediction (y=x)')
    plt.xlabel('Actual House Price (MEDV in $1000s)')
    plt.ylabel('Predicted House Price (MEDV in $1000s)')
    plt.title('Actual vs. Predicted House Prices (Test Set)', fontweight='bold', pad=12)
    plt.legend()
    plt.tight_layout()
    path_actual_pred = os.path.join('plots', 'actual_vs_predicted.png')
    plt.savefig(path_actual_pred, dpi=300)
    plt.close()
    print(f"[+] Saved: {path_actual_pred}")

    # --- 3. Residuals vs. Predicted Prices (Residual Plot) ---
    residuals = y_test - y_test_pred
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_test_pred, y=residuals, alpha=0.7, color='seagreen', edgecolor='k', s=60)
    plt.axhline(y=0, color='r', linestyle='--', lw=2.5)
    plt.xlabel('Predicted House Price (MEDV in $1000s)')
    plt.ylabel('Residuals (Actual - Predicted, in $1000s)')
    plt.title('Residuals vs. Predicted Prices (Test Set)', fontweight='bold', pad=12)
    plt.tight_layout()
    path_residual = os.path.join('plots', 'residual_plot.png')
    plt.savefig(path_residual, dpi=300)
    plt.close()
    print(f"[+] Saved: {path_residual}")

    # --- 4. Distribution of Residuals ---
    plt.figure(figsize=(8, 6))
    sns.histplot(residuals, kde=True, color='purple', bins=25, edgecolor='black', alpha=0.6)
    plt.axvline(x=0, color='red', linestyle='--', lw=2, label='Zero Error Line')
    plt.xlabel('Prediction Error (Residuals, in $1000s)')
    plt.ylabel('Frequency')
    plt.title('Distribution of Prediction Errors (Residuals)', fontweight='bold', pad=12)
    plt.legend()
    plt.tight_layout()
    path_dist = os.path.join('plots', 'residual_distribution.png')
    plt.savefig(path_dist, dpi=300)
    plt.close()
    print(f"[+] Saved: {path_dist}")

    # --- 5. Feature Importance (Standardized Coefficients) ---
    std_coefs = model_scaled.coef_
    importance_df = pd.DataFrame({
        'Feature': X_cols,
        'Standardized_Coefficient': std_coefs,
        'Absolute_Coefficient': np.abs(std_coefs)
    }).sort_values(by='Absolute_Coefficient', ascending=True)

    plt.figure(figsize=(10, 7))
    colors = ['crimson' if c < 0 else 'dodgerblue' for c in importance_df['Standardized_Coefficient']]
    bars = plt.barh(importance_df['Feature'], importance_df['Standardized_Coefficient'], color=colors, edgecolor='grey', height=0.6)
    plt.axvline(x=0, color='black', linewidth=1, linestyle='-')
    plt.xlabel('Standardized Coefficient (Magnitude & Direction of Impact)')
    plt.ylabel('Features')
    plt.title('Feature Importances (Standardized Coefficients)', fontweight='bold', pad=12)
    
    # Annotate bars with values
    for bar in bars:
        width = bar.get_width()
        align = 'right' if width < 0 else 'left'
        offset = -0.05 if width < 0 else 0.05
        plt.text(
            width + offset, 
            bar.get_y() + bar.get_height()/2, 
            f"{width:+.3f}", 
            va='center', 
            ha=align, 
            fontsize=9, 
            fontweight='bold'
        )

    plt.tight_layout()
    path_importance = os.path.join('plots', 'feature_importance.png')
    plt.savefig(path_importance, dpi=300)
    plt.close()
    print(f"[+] Saved: {path_importance}")

    # --- 6. Key Features vs Target Variables (RM & LSTAT vs MEDV) ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # RM (Rooms) vs MEDV
    sns.regplot(data=df, x='RM', y='MEDV', ax=axes[0], color='dodgerblue', 
                scatter_kws={'alpha':0.5, 's':40, 'edgecolor':'k'}, line_kws={'color':'red', 'lw':2.5})
    axes[0].set_xlabel('Average Rooms per Dwelling (RM)')
    axes[0].set_ylabel('Median Valuation in $1000s (MEDV)')
    axes[0].set_title('Average Rooms vs. House Price', fontweight='bold')
    
    # LSTAT (% Lower Status) vs MEDV
    sns.regplot(data=df, x='LSTAT', y='MEDV', ax=axes[1], color='crimson', 
                scatter_kws={'alpha':0.5, 's':40, 'edgecolor':'k'}, line_kws={'color':'blue', 'lw':2.5})
    axes[1].set_xlabel('Percentage of Lower Status Population (LSTAT)')
    axes[1].set_ylabel('Median Valuation in $1000s (MEDV)')
    axes[1].set_title('Lower Status % vs. House Price', fontweight='bold')

    plt.tight_layout()
    path_key_feats = os.path.join('plots', 'key_features_vs_target.png')
    plt.savefig(path_key_feats, dpi=300)
    plt.close()
    print(f"[+] Saved: {path_key_feats}")
    print("="*50)

def main():
    print("="*60)
    print("   SIMPLE LINEAR REGRESSION ANALYSIS & PLOT GENERATOR")
    print("="*60)
    
    # Load dataset
    df = load_data()
    
    # Split features and target
    X = df.drop(columns=['MEDV'])
    y = df['MEDV']
    X_cols = X.columns
    
    # Train-test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Fit OLS model on raw values (for standard physical interpretation)
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Fit model on scaled values (for standardized coefficients / feature importance)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model_scaled = LinearRegression()
    model_scaled.fit(X_train_scaled, y_train)
    
    # Evaluate predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)
    train_rmse = np.sqrt(train_mse)
    test_rmse = np.sqrt(test_mse)
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    # Print Performance Metrics
    print("\n" + "="*50)
    print(" MODEL PERFORMANCE METRICS")
    print("="*50)
    print(f"{'Metric':<25} | {'Training Set':<15} | {'Testing Set':<15}")
    print("-" * 61)
    print(f"{'Mean Squared Error (MSE)':<25} | {train_mse:<15.4f} | {test_mse:<15.4f}")
    print(f"{'Root MSE (RMSE)':<25} | {train_rmse:<15.4f} | {test_rmse:<15.4f}")
    print(f"{'R-squared (R2)':<25} | {train_r2:<15.4f} | {test_r2:<15.4f}")
    print("-" * 61)
    
    # Print Coefficient Interpretation
    print("\n" + "="*50)
    print(" RAW COEFFICIENTS INTERPRETATION")
    print("="*50)
    print(f"Model Intercept: {model.intercept_:.4f} (Baseline price of ${model.intercept_*1000:.2f} if all features are zero)\n")
    print(f"{'Feature':<8} | {'Raw Coeff':<10} | {'Interpretation'}")
    print("-" * 80)
    
    # Sort features by absolute raw coefficient size for presentation
    coef_df = pd.DataFrame({
        'Feature': X_cols,
        'Coefficient': model.coef_,
        'Abs_Coeff': np.abs(model.coef_)
    }).sort_values(by='Abs_Coeff', ascending=False)
    
    for _, row in coef_df.iterrows():
        feat = row['Feature']
        coef = row['Coefficient']
        direction = "increases" if coef > 0 else "decreases"
        abs_coef = abs(coef)
        
        if feat == 'CHAS':
            interpretation = f"Properties bounding the Charles River are valued ${abs_coef*1000:.2f} thousand HIGHER on average."
        elif feat == 'RM':
            interpretation = f"Each additional average room {direction} house price by ${abs_coef*1000:.2f} thousand."
        elif feat == 'PTRATIO':
            interpretation = f"Each 1-unit increase in pupil-teacher ratio {direction} house price by ${abs_coef*1000:.2f} thousand."
        elif feat == 'NOX':
            interpretation = f"A 1-ppm increase in Nitric Oxides concentration {direction} house price by ${abs_coef*1000:.2f} thousand."
        else:
            interpretation = f"Each unit increase in {feat} {direction} house price by ${abs_coef*1000:.2f} thousand."
            
        print(f"{feat:<8} | {coef:<+10.4f} | {interpretation}")
    print("-" * 80)
    
    # Generate and save all regression plots
    generate_plots(df, X_train, X_test, y_train, y_test, y_test_pred, model, model_scaled, X_cols)
    
    print("\n[+] All output plots have been successfully generated and saved to the 'plots/' folder.")
    print("    - View files: plots/correlation_heatmap.png, plots/actual_vs_predicted.png, plots/residual_plot.png, etc.")
    print("="*60)

if __name__ == "__main__":
    main()
