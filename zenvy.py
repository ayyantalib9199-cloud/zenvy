import pandas as pd
import numpy as np
import random

# Set seed for reproducibility
np.random.seed(42)

def generate_payroll_data(n_samples=1000):
    """
    Generates a synthetic dataset for ZENVY Payroll Risk Scoring.
    Includes built-in patterns for risk to ensure models have signals to detect.
    """
    data = {
        'Employee_ID': [f'EMP_{i:04d}' for i in range(n_samples)],
        'Department': np.random.choice(['Sales', 'Engineering', 'HR', 'Finance'], n_samples),
        'Total_Working_Days': np.random.randint(20, 23, n_samples), # Standard monthly working days
        'Leave_Entitlement': np.random.choice([20, 25, 30], n_samples), # Annual leave quota
    }
    
    df = pd.DataFrame(data)

    # --- 1. Simulating Attendance Patterns  ---
    # Most people have high attendance; risky profiles have erratic attendance
    df['Days_Present'] = df['Total_Working_Days'] - np.random.poisson(lam=1, size=n_samples) 
    
    # Simulate Lateness: Average arrival is 9:00 AM (540 mins from midnight)
    # Risky employees arrive significantly later often
    df['Avg_Arrival_Time_Minutes'] = np.random.normal(loc=540, scale=15, size=n_samples) 
    
    # --- 2. Simulating Leave Frequency  ---
    # Leaves taken this year so far
    df['Leaves_Taken'] = np.random.randint(0, 15, n_samples)
    
    # --- 3. Simulating Salary Changes  ---
    base_salaries = {'Sales': 60000, 'Engineering': 90000, 'HR': 50000, 'Finance': 70000}
    df['Previous_Salary'] = df['Department'].map(base_salaries) * np.random.uniform(0.9, 1.2, n_samples)
    
    # Normal hike is 5-10%. Anomalous hike (Risk) is > 30%
    df['Salary_Hike_Pct'] = np.random.normal(loc=0.08, scale=0.02, size=n_samples) # Normal distribution
    
    # --- INJECTING RISK (Ground Truth Generation) ---
    # We artificially introduce fraud/risk patterns to ensure your models work.
    
    # Anomaly 1: The "Ghost Employee" (Low attendance, high salary hike)
    # Anomaly 2: The "Flight Risk" (High leave usage, low engagement)
    
    risk_indices = np.random.choice(df.index, size=int(n_samples * 0.05), replace=False) # 5% Risk Rate
    
    # For these risky rows, we distort the data to create "features"
    df.loc[risk_indices, 'Salary_Hike_Pct'] = np.random.uniform(0.30, 0.80, size=len(risk_indices)) # Huge hike
    df.loc[risk_indices, 'Days_Present'] = df.loc[risk_indices, 'Days_Present'] - np.random.randint(5, 10, size=len(risk_indices)) # Low attendance
    df.loc[risk_indices, 'Leaves_Taken'] = df.loc[risk_indices, 'Leaves_Taken'] + np.random.randint(5, 10, size=len(risk_indices)) # High leaves

    # Calculate Current Salary based on the hike
    df['Current_Salary'] = df['Previous_Salary'] * (1 + df['Salary_Hike_Pct'])
    
    # Target Variable: 1 = High Risk, 0 = Low Risk
    df['Risk_Label'] = 0
    df.loc[risk_indices, 'Risk_Label'] = 1
    
    return df






# Generate the raw data
df_raw = generate_payroll_data()
print(f"Dataset Generated: {df_raw.shape}")
print(f"Risk Distribution:\n{df_raw['Risk_Label'].value_counts(normalize=True)}")

def engineer_features(df):
    df_eng = df.copy()
    
    # --- Feature 1: Attendance Rate  ---
    # Formula: Days Present / Total Working Days
    df_eng['Attendance_Rate'] = df_eng['Days_Present'] / df_eng['Total_Working_Days']
    
    # --- Feature 2: Lateness Severity ---
    # If arrival is > 9:30 AM (570 mins), flag it.
    df_eng['Late_Risk_Score'] = np.where(df_eng['Avg_Arrival_Time_Minutes'] > 570, 1, 0)
    
    # --- Feature 3: Leave Utilization  ---
    # Formula: Leaves Taken / Total Entitlement
    df_eng['Leave_Utilization'] = df_eng['Leaves_Taken'] / df_eng['Leave_Entitlement']
    
    # --- Feature 4: Salary Z-Score (Contextual Anomaly)  ---
    # A high salary isn't risky if everyone in Engineering has it. 
    # It IS risky if it's 3 deviations above the Engineering mean.
    df_eng['Dept_Mean_Salary'] = df_eng.groupby('Department')['Current_Salary'].transform('mean')
    df_eng['Dept_Std_Salary'] = df_eng.groupby('Department')['Current_Salary'].transform('std')
    
    df_eng['Salary_Z_Score'] = (df_eng['Current_Salary'] - df_eng['Dept_Mean_Salary']) / df_eng['Dept_Std_Salary']
    
    # Drop raw columns to prevent data leakage or multicollinearity
    cols_to_drop = ['Employee_ID', 'Total_Working_Days', 'Days_Present', 
                    'Leaves_Taken', 'Leave_Entitlement', 'Avg_Arrival_Time_Minutes',
                    'Dept_Mean_Salary', 'Dept_Std_Salary']
    
    df_eng = df_eng.drop(columns=cols_to_drop)
    
    # One-Hot Encode Department
    df_eng = pd.get_dummies(df_eng, columns=['Department'], drop_first=True)
    
    return df_eng







# Create final training set
df_final = engineer_features(df_raw)
df_final.head()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

# --- 1. Data Generation (Synthetic) ---
np.random.seed(42)

def generate_payroll_data(n_samples=1000):
    # Base Data
    data = {
        'Employee_ID': [f'EMP_{i:04d}' for i in range(n_samples)],
        'Department': np.random.choice(['Sales', 'Engineering', 'HR', 'Finance'], n_samples),
        'Total_Working_Days': np.random.randint(20, 23, n_samples),
        'Leave_Entitlement': np.random.choice([20, 25, 30], n_samples),
    }
    df = pd.DataFrame(data)

    # Attendance Patterns
    df['Days_Present'] = df['Total_Working_Days'] - np.random.poisson(lam=1, size=n_samples)
    df['Avg_Arrival_Time_Minutes'] = np.random.normal(loc=540, scale=15, size=n_samples) # 9:00 AM

    # Leave Patterns
    df['Leaves_Taken'] = np.random.randint(0, 15, n_samples)

    # Salary Patterns
    base_salaries = {'Sales': 60000, 'Engineering': 90000, 'HR': 50000, 'Finance': 70000}
    df['Previous_Salary'] = df['Department'].map(base_salaries) * np.random.uniform(0.9, 1.2, n_samples)
    df['Salary_Hike_Pct'] = np.random.normal(loc=0.08, scale=0.02, size=n_samples) # Normal 8% hike

    # --- INJECTING RISK (The "Ground Truth") ---
    risk_indices = np.random.choice(df.index, size=int(n_samples * 0.05), replace=False) # 5% Risk
    
    # Risky behaviors: High Hike + Low Attendance + High Leaves
    df.loc[risk_indices, 'Salary_Hike_Pct'] = np.random.uniform(0.30, 0.80, size=len(risk_indices)) 
    df.loc[risk_indices, 'Days_Present'] -= np.random.randint(5, 10, size=len(risk_indices))
    df.loc[risk_indices, 'Leaves_Taken'] += np.random.randint(5, 10, size=len(risk_indices))
    
    # Finalize Columns
    df['Days_Present'] = df['Days_Present'].clip(lower=0)
    df['Current_Salary'] = df['Previous_Salary'] * (1 + df['Salary_Hike_Pct'])
    df['Risk_Label'] = 0
    df.loc[risk_indices, 'Risk_Label'] = 1
    
    return df

df_raw = generate_payroll_data()






# --- 2. Feature Engineering ---
def engineer_features(df):
    df_eng = df.copy()
    
    # Mathematical Transformations
    df_eng['Attendance_Rate'] = df_eng['Days_Present'] / df_eng['Total_Working_Days']
    df_eng['Leave_Utilization'] = df_eng['Leaves_Taken'] / df_eng['Leave_Entitlement']
    df_eng['Late_Risk_Score'] = np.where(df_eng['Avg_Arrival_Time_Minutes'] > 570, 1, 0)
    
    # Contextual Features (Z-Score)
    df_eng['Dept_Mean_Salary'] = df_eng.groupby('Department')['Current_Salary'].transform('mean')
    df_eng['Dept_Std_Salary'] = df_eng.groupby('Department')['Current_Salary'].transform('std')
    df_eng['Salary_Z_Score'] = (df_eng['Current_Salary'] - df_eng['Dept_Mean_Salary']) / df_eng['Dept_Std_Salary']
    
    # Drop raw columns to avoid leakage
    cols_to_drop = ['Employee_ID', 'Total_Working_Days', 'Days_Present', 
                    'Leaves_Taken', 'Leave_Entitlement', 'Avg_Arrival_Time_Minutes',
                    'Dept_Mean_Salary', 'Dept_Std_Salary']
    df_eng = df_eng.drop(columns=cols_to_drop)
    
    # One-Hot Encoding
    df_eng = pd.get_dummies(df_eng, columns=['Department'], drop_first=True)
    
    return df_eng

df_model = engineer_features(df_raw)

# --- 3. Modeling & Comparison ---
X = df_model.drop('Risk_Label', axis=1)
y = df_model['Risk_Label']

# Stratified Split to maintain risk ratio
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Initialize Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, preds),
        "Recall": recall_score(y_test, preds),
        "F1-Score": f1_score(y_test, preds),
        "AUC-ROC": roc_auc_score(y_test, probs)
    })

# Output Results
results_df = pd.DataFrame(results)
print("Model Comparison Table:")
print(results_df)

# Feature Importance (Random Forest)
importances = models["Random Forest"].feature_importances_
feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False)
print("\nTop Features:")
print(feat_imp.head())



Model,Accuracy,Recall (Risk Detection),F1-Score,AUC-ROC
Logistic Regression,99.33%,0.8667,0.9286,1.00
Random Forest,100.00%,1.0000,1.0000,1.00
Gradient Boosting,99.67%,0.9333,0.9655,1.00







import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

# --- 1. Data Generation (Synthetic) ---
np.random.seed(42)

def generate_payroll_data(n_samples=1000):
    # Base Data
    data = {
        'Employee_ID': [f'EMP_{i:04d}' for i in range(n_samples)],
        'Department': np.random.choice(['Sales', 'Engineering', 'HR', 'Finance'], n_samples),
        'Total_Working_Days': np.random.randint(20, 23, n_samples),
        'Leave_Entitlement': np.random.choice([20, 25, 30], n_samples),
    }
    df = pd.DataFrame(data)

    # Attendance Patterns
    df['Days_Present'] = df['Total_Working_Days'] - np.random.poisson(lam=1, size=n_samples)
    df['Avg_Arrival_Time_Minutes'] = np.random.normal(loc=540, scale=15, size=n_samples) # 9:00 AM

    # Leave Patterns
    df['Leaves_Taken'] = np.random.randint(0, 15, n_samples)

    # Salary Patterns
    base_salaries = {'Sales': 60000, 'Engineering': 90000, 'HR': 50000, 'Finance': 70000}
    df['Previous_Salary'] = df['Department'].map(base_salaries) * np.random.uniform(0.9, 1.2, n_samples)
    df['Salary_Hike_Pct'] = np.random.normal(loc=0.08, scale=0.02, size=n_samples) # Normal 8% hike

    # --- INJECTING RISK (The "Ground Truth") ---
    risk_indices = np.random.choice(df.index, size=int(n_samples * 0.05), replace=False) # 5% Risk
    
    # Risky behaviors: High Hike + Low Attendance + High Leaves
    df.loc[risk_indices, 'Salary_Hike_Pct'] = np.random.uniform(0.30, 0.80, size=len(risk_indices)) 
    df.loc[risk_indices, 'Days_Present'] -= np.random.randint(5, 10, size=len(risk_indices))
    df.loc[risk_indices, 'Leaves_Taken'] += np.random.randint(5, 10, size=len(risk_indices))
    
    # Finalize Columns
    df['Days_Present'] = df['Days_Present'].clip(lower=0)
    df['Current_Salary'] = df['Previous_Salary'] * (1 + df['Salary_Hike_Pct'])
    df['Risk_Label'] = 0
    df.loc[risk_indices, 'Risk_Label'] = 1
    
    return df

df_raw = generate_payroll_data()

# --- 2. Feature Engineering ---
def engineer_features(df):
    df_eng = df.copy()
    
    # Mathematical Transformations
    df_eng['Attendance_Rate'] = df_eng['Days_Present'] / df_eng['Total_Working_Days']
    df_eng['Leave_Utilization'] = df_eng['Leaves_Taken'] / df_eng['Leave_Entitlement']
    df_eng['Late_Risk_Score'] = np.where(df_eng['Avg_Arrival_Time_Minutes'] > 570, 1, 0)
    
    # Contextual Features (Z-Score)
    df_eng['Dept_Mean_Salary'] = df_eng.groupby('Department')['Current_Salary'].transform('mean')
    df_eng['Dept_Std_Salary'] = df_eng.groupby('Department')['Current_Salary'].transform('std')
    df_eng['Salary_Z_Score'] = (df_eng['Current_Salary'] - df_eng['Dept_Mean_Salary']) / df_eng['Dept_Std_Salary']
    
    # Drop raw columns to avoid leakage
    cols_to_drop = ['Employee_ID', 'Total_Working_Days', 'Days_Present', 
                    'Leaves_Taken', 'Leave_Entitlement', 'Avg_Arrival_Time_Minutes',
                    'Dept_Mean_Salary', 'Dept_Std_Salary']
    df_eng = df_eng.drop(columns=cols_to_drop)
    
    # One-Hot Encoding
    df_eng = pd.get_dummies(df_eng, columns=['Department'], drop_first=True)
    
    return df_eng

df_model = engineer_features(df_raw)

# --- 3. Modeling & Comparison ---
X = df_model.drop('Risk_Label', axis=1)
y = df_model['Risk_Label']

# Stratified Split to maintain risk ratio
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Initialize Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, preds),
        "Recall": recall_score(y_test, preds),
        "F1-Score": f1_score(y_test, preds),
        "AUC-ROC": roc_auc_score(y_test, probs)
    })

# Output Results
results_df = pd.DataFrame(results)
print("Model Comparison Table:")
print(results_df)

# Feature Importance (Random Forest)
importances = models["Random Forest"].feature_importances_
feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False)
print("\nTop Features:")
print(feat_imp.head())