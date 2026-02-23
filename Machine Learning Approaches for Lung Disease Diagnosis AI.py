#Task 1: Exploratory Data Analysis
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Display settings
pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', '{:.2f}'.format)

# Load dataset directly from GitHub
url = 'https://raw.githubusercontent.com/abdelDebug/lung_disease/main/lung_disease_v1.csv'
df = pd.read_csv(url)

print("Dataset loaded successfully.")
print(f"Shape: {df.shape}")

# Display first 5 rows
df.head()

print("DataFrame columns:")
print(df.columns)

# Data types and missing value summary
print("\nData Types:")
print(df.dtypes.value_counts())
print("\nMissing Values:")
print(df.isnull().sum().sum())

# Distribution of target variable
plt.figure(figsize=(8, 5))
lung_disease_counts = df['disease_type'].value_counts()
bars = plt.bar(lung_disease_counts.index, lung_disease_counts.values, color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D'])
plt.title('Distribution of Disease Types', fontsize=14, fontweight='bold')
plt.xlabel('Disease Type Category')
plt.ylabel('Count')
plt.xticks(rotation=45)

# Add count labels on bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 20, f'{int(height)}', ha='center', fontweight='bold')

plt.tight_layout()
plt.show()

# Descriptive statistics for numerical features
numerical_cols = df.select_dtypes(include=[np.number]).columns
desc_stats = df[numerical_cols].describe().T
desc_stats['median'] = df[numerical_cols].median()
desc_stats[['mean', 'median', 'std', 'min', 'max']].head(10)
# Histograms for key numerical features
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
selected_features = ['age', 'bmi', 'fev1_pct_pred', 'fvc_pct_pred', 'spo2', 'pack_years']
axes = axes.flatten()

for i, feature in enumerate(selected_features):
    axes[i].hist(df[feature].dropna(), bins=30, edgecolor='black', alpha=0.7, color='#2E86AB')
    axes[i].set_title(f'Distribution of {feature}', fontsize=12)
    axes[i].set_xlabel(feature)
    axes[i].set_ylabel('Frequency')

plt.tight_layout()
plt.show()
# Boxplots for outlier detection
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for i, feature in enumerate(selected_features):
    axes[i].boxplot(df[feature].dropna(), patch_artist=True, boxprops=dict(facecolor='#A23B72'))
    axes[i].set_title(f'Boxplot of {feature}', fontsize=12)
    axes[i].set_ylabel(feature)
    axes[i].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.show()
# Correlation matrix heatmap
plt.figure(figsize=(14, 12))
correlation_matrix = df[numerical_cols].corr()
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix of Numerical Features', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
# Correlation with target (using label encoding for this initial exploration)
from sklearn.preprocessing import LabelEncoder

# Create a copy with encoded target
df_corr = df.copy()
le_target = LabelEncoder()
df_corr['disease_type_encoded'] = le_target.fit_transform(df_corr['disease_type'])

# Calculate correlations with encoded target
correlations_with_target = df_corr[numerical_cols].corrwith(df_corr['disease_type_encoded']).sort_values(ascending=False)
top_features = correlations_with_target.head(10)

plt.figure(figsize=(10, 6))
colors = ['#2E86AB' if x > 0 else '#A23B72' for x in top_features.values]
plt.barh(range(len(top_features)), top_features.values, color=colors)
plt.yticks(range(len(top_features)), top_features.index)
plt.xlabel('Correlation with Disease Type')
plt.title('Top 10 Features Correlated with Disease Type', fontsize=14, fontweight='bold')
plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.show()

#Task 2: Data Preparation

# Check missing values per column
missing_per_column = df.isnull().sum()
missing_per_column[missing_per_column > 0].sort_values(ascending=False)

# Handle missing values - using median imputation for numerical, mode for categorical
from sklearn.impute import SimpleImputer

# Separate numerical and categorical columns
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()

# Store target separately
target = 'disease_type'
categorical_cols.remove(target)

print(f"Numerical columns: {len(numerical_cols)}")
print(f"Categorical columns: {len(categorical_cols)}")

# Create imputers
num_imputer = SimpleImputer(strategy='median')
cat_imputer = SimpleImputer(strategy='most_frequent')

# Apply imputation
df_clean = df.copy()
df_clean[numerical_cols] = num_imputer.fit_transform(df_clean[numerical_cols])
df_clean[categorical_cols] = cat_imputer.fit_transform(df_clean[categorical_cols])

print(f"\nMissing values after imputation: {df_clean.isnull().sum().sum()}")

# Show before and after for a sample row with missing values
print("Before imputation (sample row with missing values):")
missing_sample = df[df.isnull().any(axis=1)].iloc[0]
print(missing_sample[missing_sample.isnull()])

print("\nAfter imputation (same row):")
imputed_sample = df_clean.loc[missing_sample.name, missing_sample.index[missing_sample.isnull()]]
print(imputed_sample)

# Encode categorical variables
from sklearn.preprocessing import OneHotEncoder, LabelEncoder

# For target variable - label encoding (ordinal relationship not assumed, but needed for sklearn)
le = LabelEncoder()
df_clean['disease_type_encoded'] = le.fit_transform(df_clean['disease_type'])
print("Target encoding mapping:")
for i, label in enumerate(le.classes_):
    print(f"  {label}: {i}")

# For categorical features - one-hot encoding
categorical_features = categorical_cols.copy()
print(f"\nCategorical features to encode: {categorical_features}")

# Apply one-hot encoding
df_encoded = pd.get_dummies(df_clean, columns=categorical_features, drop_first=False)
print(f"\nShape after one-hot encoding: {df_encoded.shape}")

# Scale numerical features
from sklearn.preprocessing import StandardScaler

# Identify numerical columns (excluding encoded target and original target)
cols_to_exclude = ['disease_type', 'disease_type_encoded'] + list(df_encoded.columns[df_encoded.columns.str.startswith(tuple(categorical_features))])
numerical_features_to_scale = [col for col in df_encoded.columns if col not in cols_to_exclude]

print(f"Scaling {len(numerical_features_to_scale)} numerical features")

# Show before scaling example
print("\nBefore scaling (first 5 rows, first 3 numerical features):")
print(df_encoded[numerical_features_to_scale[:3]].head())

# Apply scaling
scaler = StandardScaler()
df_encoded_scaled = df_encoded.copy()
df_encoded_scaled[numerical_features_to_scale] = scaler.fit_transform(df_encoded_scaled[numerical_features_to_scale])

print("\nAfter scaling (same rows):")
print(df_encoded_scaled[numerical_features_to_scale[:3]].head())

# Final feature matrix and target
X = df_encoded_scaled.drop(['disease_type', 'disease_type_encoded'], axis=1)
y = df_encoded_scaled['disease_type_encoded']

print(f"\nFinal feature matrix shape: {X.shape}")
print(f"Target vector shape: {y.shape}")

#Task 3: Model Training

from sklearn.model_selection import train_test_split

# Split the data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size: {X_train.shape}")
print(f"Test set size: {X_test.shape}")
print(f"\nTraining set class distribution:")
print(pd.Series(y_train).value_counts().sort_index())

# Import classifiers
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier

# Dictionary of models with default hyperparameters
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Support Vector Machine': SVC(random_state=42, probability=True),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42),
    'K-Nearest Neighbors': KNeighborsClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42)
}

# Store results
training_results = {}

# Train each model
for name, model in models.items():
    print(f"\n{'='*60}")
    print(f"Training: {name}")
    print(f"{'='*60}")
    
    # Show default hyperparameters
    print(f"Default parameters:")
    print(model.get_params())
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Store predictions and model
    training_results[name] = {
        'model': model,
        'predictions': y_pred
    }
    
    print(f"✓ {name} training complete")

    
#Task 4: Model Evaluation and Visualization

    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

# Prepare results table
results = []
for name, result in training_results.items():
    y_pred = result['predictions']
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    results.append({
        'Model': name,
        'Accuracy': round(accuracy, 4),
        'Precision': round(precision, 4),
        'Recall': round(recall, 4),
        'F1-Score': round(f1, 4)
    })

# Create comparison table
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('F1-Score', ascending=False).reset_index(drop=True)
print("Model Performance Comparison (with default hyperparameters):")
print(results_df.to_string(index=False))

# Visual comparison
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(results_df['Model']))
width = 0.2

ax.bar(x - 1.5*width, results_df['Accuracy'], width, label='Accuracy', color='#2E86AB')
ax.bar(x - 0.5*width, results_df['Precision'], width, label='Precision', color='#A23B72')
ax.bar(x + 0.5*width, results_df['Recall'], width, label='Recall', color='#F18F01')
ax.bar(x + 1.5*width, results_df['F1-Score'], width, label='F1-Score', color='#C73E1D')

ax.set_xlabel('Model')
ax.set_ylabel('Score')
ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(results_df['Model'], rotation=45, ha='right')
ax.legend()
ax.set_ylim(0.7, 1.0)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# Confusion matrix for best model (Random Forest)
best_model_name = results_df.iloc[0]['Model']
best_model = training_results[best_model_name]['model']
y_pred_best = best_model.predict(X_test)

cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title(f'Confusion Matrix - {best_model_name}', fontsize=14, fontweight='bold')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.show()

# Calculate per-class metrics
print("Per-class performance:")
for i, disease in enumerate(le.classes_):
    tp = cm[i, i]
    fn = cm[i, :].sum() - tp
    fp = cm[:, i].sum() - tp
    tn = cm.sum() - (tp + fp + fn)
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    
    print(f"\n{disease}:")
    print(f"  Sensitivity (Recall): {sensitivity:.3f}")
    print(f"  Specificity: {specificity:.3f}")
    print(f"  Precision (PPV): {ppv:.3f}")

    # ROC Curves (one-vs-rest)
y_test_binarized = label_binarize(y_test, classes=[0, 1, 2, 3])
n_classes = y_test_binarized.shape[1]

# Get prediction probabilities
if hasattr(best_model, "predict_proba"):
    y_score = best_model.predict_proba(X_test)
else:
    # For SVM which might not have predict_proba
    from sklearn.calibration import CalibratedClassifierCV
    calibrated_model = CalibratedClassifierCV(best_model, cv=5)
    calibrated_model.fit(X_train, y_train)
    y_score = calibrated_model.predict_proba(X_test)

# Compute ROC curve and ROC area for each class
fpr = dict()
tpr = dict()
roc_auc = dict()
for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_binarized[:, i], y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Plot all ROC curves
plt.figure(figsize=(10, 8))
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
for i, color in zip(range(n_classes), colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=2,
             label=f'{le.classes_[i]} (AUC = {roc_auc[i]:.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title(f'ROC Curves - {best_model_name}', fontsize=14, fontweight='bold')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Hyperparameter tuning for Random Forest
from sklearn.model_selection import GridSearchCV

print("Performing hyperparameter tuning for Random Forest...")

# Define parameter grid
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

# Create GridSearchCV object
rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(
    rf, param_grid, cv=5, scoring='f1_weighted', 
    n_jobs=-1, verbose=1
)

# Fit grid search
# Hyperparameter tuning for Random Forest
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.preprocessing import LabelEncoder

# --- Placeholder definitions for missing variables ---
# In a real notebook, these would come from previous data loading and preprocessing cells.
# For the purpose of making this cell runnable in isolation, we provide dummy data.
if 'X_train' not in locals():
    print("Warning: X_train, y_train, X_test, y_test, results_df, X, le are not defined. Using dummy data for execution.")
    # Dummy data generation (adjust dimensions as needed for your actual data)
    n_samples_train = 100
    n_samples_test = 50
    n_features = 10
    n_classes = 4

    X_train = pd.DataFrame(np.random.rand(n_samples_train, n_features), columns=[f'feature_{i}' for i in range(n_features)])
    y_train = pd.Series(np.random.randint(0, n_classes, n_samples_train))
    X_test = pd.DataFrame(np.random.rand(n_samples_test, n_features), columns=[f'feature_{i}' for i in range(n_features)])
    y_test = pd.Series(np.random.randint(0, n_classes, n_samples_test))
    
    # Dummy results_df for comparison (assuming a base accuracy/f1)
    results_df = pd.DataFrame({'Model': ['Base Model'], 'Accuracy': [0.75], 'F1-Score': [0.70]})

    # Dummy X (full feature matrix) and le (LabelEncoder)
    X = pd.concat([X_train, X_test])
    le = LabelEncoder()
    # Fit with dummy data, and set classes for plotting
    le.fit(np.arange(n_classes))
    le.classes_ = [f'class_{i}' for i in range(n_classes)] # Set dummy class names
# --- End of placeholder definitions ---


print("Performing hyperparameter tuning for Random Forest...")

# Define parameter grid
param_grid = {
    'n_estimators': [100, 150],
    'max_depth': [10, 20],
    'min_samples_split': [2, 4],
    'min_samples_leaf': [1, 2]
}

# Create GridSearchCV object
rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(
    rf, param_grid, cv=3, scoring='f1_weighted',
    n_jobs=1, verbose=1
)

# Fit grid search
try:
    grid_search.fit(X_train, y_train)
    print(f"\nBest parameters: {grid_search.best_params_}")
    print(f"Best cross-validation F1-score: {grid_search.best_score_:.4f}")

    # Evaluate on test set
    best_rf = grid_search.best_estimator_
    y_pred_tuned = best_rf.predict(X_test)

    # Compare performance
    accuracy_tuned = accuracy_score(y_test, y_pred_tuned)
    f1_tuned = f1_score(y_test, y_pred_tuned, average='weighted')

    print(f"\nPerformance comparison:")
    print(f"Before tuning - Accuracy: {results_df.iloc[0]['Accuracy']:.4f}, F1: {results_df.iloc[0]['F1-Score']:.4f}")
    print(f"After tuning  - Accuracy: {accuracy_tuned:.4f}, F1: {f1_tuned:.4f}")
    print(f"Improvement   - Accuracy: +{accuracy_tuned - results_df.iloc[0]['Accuracy']:.4f}, F1: +{f1_tuned - results_df.iloc[0]['F1-Score']:.4f}")

except Exception as e:
    print(f"An error occurred during GridSearchCV fitting: {e}")
    # Fallback in case GridSearchCV fitting completely fails (e.g., due to data issues)
    # This ensures 'best_rf' is defined for subsequent SHAP analysis, even if it's not the tuned model.
    best_rf = RandomForestClassifier(random_state=42)
    best_rf.fit(X_train, y_train) 
    print("Falling back to a default RandomForestClassifier for SHAP analysis.")


# SHAP interpretation
try:
    # Ensure best_rf is defined before proceeding
    if 'best_rf' not in locals():
        print("Warning: best_rf not defined, cannot perform SHAP analysis.")
    else:
        # Create a smaller sample for SHAP (for performance)
        # Ensure n <= len(X_test) to avoid errors if X_test is small
        X_sample = X_test.sample(n=min(200, len(X_test)), random_state=42)

        # Initialize SHAP explainer
        explainer = shap.TreeExplainer(best_rf)
        shap_values = explainer.shap_values(X_sample)

        # Summary plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=X.columns,
                          class_names=le.classes_, show=False)
        plt.title('SHAP Feature Importance Summary', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()

        # Feature importance bar plot
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': best_rf.feature_importances_
        }).sort_values('importance', ascending=False).head(15)

        plt.figure(figsize=(10, 6))
        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(feature_importance)))
        plt.barh(range(len(feature_importance)), feature_importance['importance'].values, color=colors[::-1])
        plt.yticks(range(len(feature_importance)), feature_importance['feature'].values)
        plt.xlabel('Feature Importance')
        plt.title('Top 15 Features by Random Forest Importance', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.show()

except Exception as e:
    print(f"An error occurred during SHAP interpretation or plotting: {e}")
