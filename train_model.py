import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier

print("Loading Dataset...")


df = pd.read_csv("data/European_Bank.csv")

print(df.head())

print("Checking Missing Values")
print(df.isnull().sum())

df.drop(['CustomerId', 'Surname'], axis=1, inplace=True)

# =========================
# FEATURE ENGINEERING
# =========================

print("Performing Feature Engineering...")

# Balance Salary Ratio

df['BalanceSalaryRatio'] = df['Balance'] / (df['EstimatedSalary'] + 1)

# Product Usage

df['ProductUsage'] = df['NumOfProducts'] * df['IsActiveMember']

# Age Tenure Interaction

df['AgeTenure'] = df['Age'] * df['Tenure']

# =========================
# ENCODING
# =========================

print("Encoding Categorical Variables...")

# Convert categorical to numeric

df = pd.get_dummies(df, columns=['Geography', 'Gender'], drop_first=True)

# =========================
# SPLIT FEATURES & TARGET
# =========================

X = df.drop('Exited', axis=1)
y = df['Exited']

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# =========================
# FEATURE SCALING
# =========================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# MODEL TRAINING
# =========================

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest': RandomForestClassifier(
        n_estimators=300,
        random_state=42
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        random_state=42
    )
}

results = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    if name == 'Logistic Regression':
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)
        probabilities = model.predict_proba(X_test_scaled)[:,1]
    else:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:,1]

    accuracy = accuracy_score(y_test, predictions)
    roc_auc = roc_auc_score(y_test, probabilities)

    results[name] = {
        'Accuracy': accuracy,
        'ROC-AUC': roc_auc
    }

    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")

    print("\nClassification Report")
    print(classification_report(y_test, predictions))

    # =========================
# BEST MODEL
# =========================

best_model = models['Random Forest']

# =========================
# FEATURE IMPORTANCE
# =========================

importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': best_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by='Importance',
    ascending=False
)

print("\nTop Features")
print(importance_df.head(10))

# =========================
# VISUALIZATION
# =========================

plt.figure(figsize=(12,6))

sns.barplot(
    data=importance_df.head(10),
    x='Importance',
    y='Feature'
)

plt.title('Top 10 Important Features')
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.show()

# =========================
# ROC CURVE
# =========================

rf_probs = best_model.predict_proba(X_test)[:,1]

fpr, tpr, thresholds = roc_curve(y_test, rf_probs)

plt.figure(figsize=(8,6))
plt.plot(fpr, tpr)
plt.plot([0,1],[0,1],'--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.savefig('roc_curve.png')
plt.show()

# =========================
# SAVE MODEL
# =========================

joblib.dump(best_model, 'models/churn_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(X.columns.tolist(), 'models/model_columns.pkl')

print("\nModel Saved Successfully!")

# =========================
# CHURN RISK SCORING
# =========================

sample_probs = best_model.predict_proba(X_test)[:,1]

risk_scores = pd.DataFrame({
    'Churn_Probability': sample_probs
})

def risk_category(prob):

    if prob >= 0.70:
        return 'High Risk'

    elif prob >= 0.40:
        return 'Medium Risk'

    else:
        return 'Low Risk'


risk_scores['Risk_Level'] = risk_scores['Churn_Probability'].apply(risk_category)

print(risk_scores.head())

print("\nProject Completed Successfully!")
