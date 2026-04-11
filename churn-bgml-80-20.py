# ============================================================
# CODVEDA INTERNSHIP - LEVEL 3, TASK 1
# Predictive Modeling — Customer Churn Classification
# Dataset: Churn Prediction Data
# ============================================================

# --- STEP 1: Import Libraries ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Classification models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Evaluation metrics
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score,
                              confusion_matrix, classification_report)

# Hyperparameter tuning
from sklearn.model_selection import GridSearchCV

# Feature scaling and encoding
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Set visual style
sns.set_theme(style="whitegrid")


# --- STEP 2: Load the Datasets ---
# The data is already split into train (80%) and test (20%) for us
train = pd.read_csv('churn-bigml-80.csv')
test = pd.read_csv('churn-bigml-20.csv')

print("=" * 60)
print("LEVEL 3 - TASK 1: CHURN PREDICTION CLASSIFICATION")
print("=" * 60)
print(f"Training set: {train.shape[0]} rows x {train.shape[1]} columns")
print(f"Testing set:  {test.shape[0]} rows x {test.shape[1]} columns")
print(f"\nTarget: Churn (True = customer left, False = stayed)")
print(f"\nChurn distribution in training set:")
print(train['Churn'].value_counts())
print(f"\nChurn rate: {train['Churn'].mean()*100:.1f}%")


# --- STEP 3: Preprocessing ---
print("\n" + "=" * 60)
print("STEP 3: Preprocessing")
print("=" * 60)

# Combine train and test temporarily so we encode them the same way
# This avoids mismatched categories between train and test
combined = pd.concat([train, test], axis=0).reset_index(drop=True)

# --- Handle Categorical Columns ---
# LabelEncoder converts text categories to numbers
# e.g. 'Yes'/'No' → 1/0, 'KS'/'OH'... → 0/1/2...
le = LabelEncoder()

categorical_cols = ['State', 'International plan', 'Voice mail plan']
for col in categorical_cols:
    combined[col] = le.fit_transform(combined[col])
    print(f"Encoded '{col}' to numbers")

# Convert Churn from True/False to 1/0
combined['Churn'] = combined['Churn'].astype(int)
print("Converted 'Churn' from True/False to 1/0")

# Split back into train and test
train_processed = combined.iloc[:len(train)].copy()
test_processed = combined.iloc[len(train):].copy()

# --- Separate Features and Target ---
# X = all input features (drop target column)
# y = target we want to predict (Churn)
X_train = train_processed.drop('Churn', axis=1)
y_train = train_processed['Churn']

X_test = test_processed.drop('Churn', axis=1)
y_test = test_processed['Churn']

print(f"\nFeature matrix shape: {X_train.shape}")
print(f"Target vector shape:  {y_train.shape}")

# --- Scale the Features ---
# Logistic Regression needs scaled features to work well
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("\nFeatures scaled using StandardScaler ✅")


# --- STEP 4: Train Multiple Classification Models ---
print("\n" + "=" * 60)
print("STEP 4: Training 3 Classification Models")
print("=" * 60)

# --- Model 1: Logistic Regression ---
# Good baseline model — predicts probability of churning
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)
print("✅ Logistic Regression trained")

# --- Model 2: Decision Tree ---
# Learns a series of if/else rules from the data
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)  # Decision trees don't need scaling
dt_pred = dt_model.predict(X_test)
print("✅ Decision Tree trained")

# --- Model 3: Random Forest ---
# Builds many decision trees and combines their predictions
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
print("✅ Random Forest trained")


# --- STEP 5: Evaluate All Models ---
print("\n" + "=" * 60)
print("STEP 5: Model Evaluation")
print("=" * 60)

# Function to print all metrics for a model
def evaluate_model(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    print(f"\n--- {name} ---")
    print(f"  Accuracy:  {acc:.4f}  ({acc*100:.1f}%)")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    return {'Model': name, 'Accuracy': acc, 'Precision': prec,
            'Recall': rec, 'F1-Score': f1}

results = []
results.append(evaluate_model("Logistic Regression", y_test, lr_pred))
results.append(evaluate_model("Decision Tree", y_test, dt_pred))
results.append(evaluate_model("Random Forest", y_test, rf_pred))

# Summary table
results_df = pd.DataFrame(results).set_index('Model')
print("\n\n📊 MODEL COMPARISON SUMMARY:")
print(results_df.round(4).to_string())


# --- STEP 6: Visualizations ---

# --- Plot 1: Model Comparison Bar Chart ---
fig, axes = plt.subplots(1, 4, figsize=(18, 6))
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
colors = ['#3498db', '#e74c3c', '#2ecc71']

for i, metric in enumerate(metrics):
    values = results_df[metric].values
    bars = axes[i].bar(results_df.index, values, color=colors, edgecolor='white')
    axes[i].set_title(metric, fontsize=13, fontweight='bold')
    axes[i].set_ylim(0, 1.1)
    axes[i].set_xticks(range(len(results_df.index)))
    axes[i].set_xticklabels(results_df.index, rotation=15, ha='right', fontsize=9)
    # Add value labels on top of bars
    for bar, val in zip(bars, values):
        axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                     f'{val:.2f}', ha='center', fontsize=10, fontweight='bold')

plt.suptitle('Model Comparison — Accuracy, Precision, Recall, F1-Score',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('model_comparison.png', bbox_inches='tight')
plt.show()
print("\n✅ Chart saved: 'model_comparison.png'")


# --- Plot 2: Confusion Matrices for All 3 Models ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
model_names = ['Logistic Regression', 'Decision Tree', 'Random Forest']
predictions = [lr_pred, dt_pred, rf_pred]

for i, (name, pred) in enumerate(zip(model_names, predictions)):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                xticklabels=['No Churn', 'Churn'],
                yticklabels=['No Churn', 'Churn'])
    axes[i].set_title(f'{name}\nConfusion Matrix', fontsize=12, fontweight='bold')
    axes[i].set_xlabel('Predicted', fontsize=11)
    axes[i].set_ylabel('Actual', fontsize=11)

plt.tight_layout()
plt.savefig('confusion_matrices.png', bbox_inches='tight')
plt.show()
print("✅ Chart saved: 'confusion_matrices.png'")


# --- Plot 3: Feature Importance from Random Forest ---
# Random Forest can tell us which features matter most for predicting churn
feature_importance = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=True)

plt.figure(figsize=(10, 8))
plt.barh(feature_importance['Feature'], feature_importance['Importance'],
         color='steelblue', edgecolor='white')
plt.xlabel('Importance Score', fontsize=13)
plt.title('Feature Importance — Random Forest\n(Which features predict churn best?)',
          fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('feature_importance.png', bbox_inches='tight')
plt.show()
print("✅ Chart saved: 'feature_importance.png'")


# --- STEP 7: Hyperparameter Tuning on Random Forest ---
print("\n" + "=" * 60)
print("STEP 7: Hyperparameter Tuning (Grid Search) on Random Forest")
print("=" * 60)
print("This may take a minute...")

# Grid search tries different combinations of parameters
# to find the best settings for the model
param_grid = {
    'n_estimators': [50, 100],       # number of trees
    'max_depth': [None, 10, 20],     # how deep each tree can go
    'min_samples_split': [2, 5]      # minimum samples to split a node
}

# cv=3 means 3-fold cross validation
# scoring='f1' means we optimize for F1-score
grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid, cv=3, scoring='f1', n_jobs=-1
)
grid_search.fit(X_train, y_train)

print(f"\nBest parameters found: {grid_search.best_params_}")
print(f"Best cross-validation F1-score: {grid_search.best_score_:.4f}")

# Evaluate the tuned model
best_model = grid_search.best_estimator_
best_pred = best_model.predict(X_test)
best_f1 = f1_score(y_test, best_pred)
best_acc = accuracy_score(y_test, best_pred)

print(f"\nTuned Random Forest on Test Set:")
print(f"  Accuracy: {best_acc:.4f} ({best_acc*100:.1f}%)")
print(f"  F1-Score: {best_f1:.4f}")
print(f"\nDetailed Classification Report:")
print(classification_report(y_test, best_pred,
                             target_names=['No Churn', 'Churn']))


# --- Plot 4: Churn Distribution ---
plt.figure(figsize=(8, 6))
churn_counts = train['Churn'].value_counts()
colors_pie = ['#2ecc71', '#e74c3c']
plt.pie(churn_counts.values, labels=['No Churn', 'Churn'],
        autopct='%1.1f%%', colors=colors_pie,
        startangle=90, textprops={'fontsize': 13})
plt.title('Customer Churn Distribution in Training Data',
          fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('churn_distribution.png', bbox_inches='tight')
plt.show()
print("✅ Chart saved: 'churn_distribution.png'")


# --- STEP 8: Final Summary ---
print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)
best_model_name = results_df['F1-Score'].idxmax()
print(f"\n🏆 Best performing model: {best_model_name}")
print(f"   F1-Score: {results_df.loc[best_model_name, 'F1-Score']:.4f}")
print(f"   Accuracy: {results_df.loc[best_model_name, 'Accuracy']:.4f}")

top_features = feature_importance.tail(3)['Feature'].tolist()
print(f"\n🔑 Top 3 features predicting churn:")
for f in reversed(top_features):
    print(f"   - {f}")

print("\n✅ Task 1 - Predictive Modeling (Classification) COMPLETE!")
print("\n4 chart files saved:")
print("  - model_comparison.png")
print("  - confusion_matrices.png")
print("  - feature_importance.png")
print("  - churn_distribution.png")







