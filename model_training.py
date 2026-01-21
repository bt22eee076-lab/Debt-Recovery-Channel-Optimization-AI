import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Install required packages
print("Installing required ML packages if needed...")
import subprocess
import sys

def install_package(package):
    try:
        __import__(package.replace('-', '_'))
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# Install required packages
required_packages = [
    'scikit-learn',
    'xgboost',
    'lightgbm',
    'catboost'
]

for package in required_packages:
    install_package(package)

print("=" * 80)
print("MACHINE LEARNING MODEL FOR DEBT RECOVERY OPTIMIZATION")
print("=" * 80)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# 1. LOAD PROCESSED DATA
print("\n1️⃣ Loading processed data...")

train = pd.read_csv('train_processed.csv')
test = pd.read_csv('test_processed.csv')

print(f"✅ Data loaded:")
print(f"   Train: {train.shape}")
print(f"   Test: {test.shape}")

# Display feature info
print(f"\n📊 Train data columns ({len(train.columns)} total):")
print(f"   Numeric features: {len(train.select_dtypes(include=[np.number]).columns)}")
print(f"   Object features: {len(train.select_dtypes(include=['object']).columns)}")

# 2. PREPARE DATA FOR MODELING
print("\n2️⃣ Preparing data for modeling...")

# Separate features and target
X = train.drop(['id', 'TARGET', 'suggested_action'], axis=1, errors='ignore')
y = train['TARGET']

# Save test IDs for submission
test_ids = test['id'].copy()

# Prepare test data (same features as X)
X_test = test.drop(['id', 'suggested_action'], axis=1, errors='ignore')

# Ensure test has same columns as train (aligned)
missing_cols = set(X.columns) - set(X_test.columns)
for col in missing_cols:
    X_test[col] = 0

# Reorder test columns to match train
X_test = X_test[X.columns]

print(f"✅ Data prepared:")
print(f"   Training features: {X.shape}")
print(f"   Test features: {X_test.shape}")
print(f"   Target range: [{y.min():.3f}, {y.max():.3f}]")

# 3. TRAIN-VALIDATION SPLIT
print("\n3️⃣ Creating train-validation split...")

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

print(f"✅ Data split:")
print(f"   Train: {X_train.shape}")
print(f"   Validation: {X_val.shape}")

# 4. DEFINE MODELS TO TRY
print("\n4️⃣ Initializing models...")

models = {
    'Random Forest': RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),
    'Gradient Boosting': GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42
    ),
    'XGBoost': xgb.XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        n_jobs=-1,
        verbosity=0
    ),
    'LightGBM': lgb.LGBMRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    ),
    'CatBoost': CatBoostRegressor(
        iterations=100,
        learning_rate=0.1,
        depth=6,
        random_state=42,
        verbose=False
    ),
    'Ridge Regression': Ridge(alpha=1.0, random_state=42),
    'Lasso Regression': Lasso(alpha=0.001, random_state=42, max_iter=10000)
}

print(f"✅ {len(models)} models initialized")

# 5. TRAIN AND EVALUATE MODELS
print("\n5️⃣ Training and evaluating models...")
print("-" * 80)

results = []
val_predictions = {}

for name, model in models.items():
    print(f"\n📊 Training {name}...")
    
    try:
        # Train model
        model.fit(X_train, y_train)
        
        # Predict on validation set
        y_pred = model.predict(X_val)
        
        # Clip predictions to [0, 1] range (probability)
        y_pred = np.clip(y_pred, 0, 1)
        
        # Calculate metrics
        mse = mean_squared_error(y_val, y_pred)
        mae = mean_absolute_error(y_val, y_pred)
        r2 = r2_score(y_val, y_pred)
        
        # Store results
        results.append({
            'Model': name,
            'MSE': mse,
            'RMSE': np.sqrt(mse),
            'MAE': mae,
            'R²': r2
        })
        
        # Store predictions for ensemble
        val_predictions[name] = y_pred
        
        print(f"   ✓ MSE: {mse:.4f}")
        print(f"   ✓ RMSE: {np.sqrt(mse):.4f}")
        print(f"   ✓ MAE: {mae:.4f}")
        print(f"   ✓ R²: {r2:.4f}")
        
        # Cross-validation for more robust evaluation
        cv_scores = cross_val_score(model, X_train, y_train, 
                                   cv=5, scoring='neg_mean_squared_error')
        cv_rmse = np.sqrt(-cv_scores.mean())
        print(f"   ✓ 5-Fold CV RMSE: {cv_rmse:.4f}")
        
    except Exception as e:
        print(f"   ✗ Error training {name}: {e}")

# 6. DISPLAY MODEL COMPARISON
print("\n" + "=" * 80)
print("6️⃣ MODEL PERFORMANCE COMPARISON")
print("=" * 80)

results_df = pd.DataFrame(results).sort_values('RMSE')
print("\n📈 Performance Metrics (sorted by RMSE):")
print(results_df.to_string(index=False))

# 7. ENSEMBLE MODEL (Weighted Average of Best Models)
print("\n7️⃣ Creating ensemble model...")

# Select top 3 models by R² score
top_models = results_df.nlargest(3, 'R²')['Model'].tolist()
print(f"   Selected top models for ensemble: {top_models}")

# Create weighted ensemble predictions
ensemble_pred = np.zeros_like(y_val)
weights = []

for model_name in top_models:
    if model_name in val_predictions:
        # Weight by R² score (better models get higher weight)
        model_r2 = results_df[results_df['Model'] == model_name]['R²'].values[0]
        weight = max(0, model_r2)  # Ensure non-negative weight
        weights.append(weight)
        ensemble_pred += weight * val_predictions[model_name]

# Normalize by sum of weights
if sum(weights) > 0:
    ensemble_pred = ensemble_pred / sum(weights)
    ensemble_pred = np.clip(ensemble_pred, 0, 1)
    
    # Evaluate ensemble
    ensemble_mse = mean_squared_error(y_val, ensemble_pred)
    ensemble_mae = mean_absolute_error(y_val, ensemble_pred)
    ensemble_r2 = r2_score(y_val, ensemble_pred)
    
    print(f"\n📊 Ensemble Performance:")
    print(f"   ✓ MSE: {ensemble_mse:.4f}")
    print(f"   ✓ RMSE: {np.sqrt(ensemble_mse):.4f}")
    print(f"   ✓ MAE: {ensemble_mae:.4f}")
    print(f"   ✓ R²: {ensemble_r2:.4f}")
    
    # Add to results
    results.append({
        'Model': 'Ensemble (Weighted)',
        'MSE': ensemble_mse,
        'RMSE': np.sqrt(ensemble_mse),
        'MAE': ensemble_mae,
        'R²': ensemble_r2
    })
else:
    print("   ⚠️ Could not create ensemble (no valid models)")

# 8. FEATURE IMPORTANCE ANALYSIS
print("\n8️⃣ Analyzing feature importance...")

# Use the best model for feature importance
best_model_name = results_df.iloc[0]['Model']
best_model = models[best_model_name]

# Retrain best model on full training data
print(f"   Retraining best model ({best_model_name}) on full training data...")
best_model.fit(X, y)

# Get feature importance
if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
    feature_names = X.columns
    
    # Create importance dataframe
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    print(f"\n🔝 Top 15 Most Important Features:")
    for i, row in importance_df.head(15).iterrows():
        print(f"   {row['Feature']:40s}: {row['Importance']:.4f}")
    
    # Save feature importance
    importance_df.to_csv('feature_importance.csv', index=False)
    print(f"   ✅ Feature importance saved to 'feature_importance.csv'")
    
    # Visualize top features
    plt.figure(figsize=(10, 8))
    top_features = importance_df.head(15)
    plt.barh(range(len(top_features)), top_features['Importance'])
    plt.yticks(range(len(top_features)), top_features['Feature'])
    plt.xlabel('Importance')
    plt.title(f'Top 15 Feature Importance ({best_model_name})')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
    print(f"   ✅ Feature importance visualization saved to 'feature_importance.png'")
else:
    print(f"   ⚠️ {best_model_name} doesn't support feature_importances_")

# 9. MAKE FINAL PREDICTIONS ON TEST SET
print("\n9️⃣ Making predictions on test set...")

# Use best model to predict on test data
test_predictions = best_model.predict(X_test)

# Clip predictions to [0, 1] range
test_predictions = np.clip(test_predictions, 0, 1)

print(f"   Test predictions shape: {test_predictions.shape}")
print(f"   Prediction range: [{test_predictions.min():.3f}, {test_predictions.max():.3f}]")
print(f"   Mean prediction: {test_predictions.mean():.3f}")

# 10. CREATE SUBMISSION FILE
print("\n🔟 Creating submission file...")

submission = pd.DataFrame({
    'id': test_ids,
    'TARGET': test_predictions
})

# Ensure we have predictions for all test IDs
print(f"   Submission shape: {submission.shape}")
print(f"   Unique IDs: {submission['id'].nunique()}")

# Save submission
submission.to_csv('submission.csv', index=False)
print(f"   ✅ Submission saved to 'submission.csv'")

# 11. SAVE MODEL FOR FUTURE USE
print("\n1️⃣1️⃣ Saving model and artifacts...")

# Save the best model
joblib.dump(best_model, 'best_model.pkl')
print(f"   ✅ Model saved to 'best_model.pkl'")

# Save feature names
with open('feature_names.txt', 'w') as f:
    for feature in X.columns:
        f.write(f"{feature}\n")
print(f"   ✅ Feature names saved to 'feature_names.txt'")

# 12. ROI CALCULATION (Business Impact)
print("\n1️⃣2️⃣ Estimating business impact...")

# Action costs (from earlier)
action_costs = {
    'ACTION_BOT': 10,
    'ACTION_DIGITAL': 1,
    'ACTION_FIELD': 150,
    'ACTION_HUMAN_CALL': 50
}

# Add predictions to test data for analysis
test_with_pred = test.copy()
test_with_pred['predicted_P_pay'] = test_predictions

# Calculate expected ROI for each action
roi_results = []
for action in action_costs.keys():
    action_mask = test_with_pred['suggested_action'] == action
    if action_mask.any():
        action_data = test_with_pred[action_mask]
        avg_P_pay = action_data['predicted_P_pay'].mean()
        cost = action_costs[action]
        
        # Simple ROI calculation (assuming average payment amount)
        # In reality, you'd use the actual payment amounts
        avg_payment = 50000  # Example average payment
        expected_recovery = avg_P_pay * avg_payment
        roi = (expected_recovery - cost) / cost if cost > 0 else 0
        
        roi_results.append({
            'Action': action.replace('ACTION_', ''),
            'Avg_P_pay': avg_P_pay,
            'Cost': cost,
            'Expected_ROI': roi,
            'Count': action_mask.sum()
        })

roi_df = pd.DataFrame(roi_results)
print("\n💰 Expected ROI by Action Type:")
print(roi_df.to_string(index=False))

# 13. FINAL SUMMARY
print("\n" + "=" * 80)
print("🎯 PROJECT SUMMARY & NEXT STEPS")
print("=" * 80)

print(f"\n✅ COMPLETED TASKS:")
print(f"1. Processed {X.shape[0]} training samples with {X.shape[1]} features")
print(f"2. Trained and evaluated {len(models)} ML models")
print(f"3. Best model: {best_model_name} (RMSE: {results_df.iloc[0]['RMSE']:.4f})")
print(f"4. Created submission file for {len(submission)} test samples")
print(f"5. Analyzed feature importance and business impact")

print(f"\n📊 KEY FINDINGS:")
print(f"• Best performing model: {best_model_name}")
print(f"• Top predictive features: Answered call rates")
print(f"• Test predictions range: {test_predictions.min():.3f} to {test_predictions.max():.3f}")
print(f"• Average predicted P_pay: {test_predictions.mean():.3f}")

print(f"\n📁 GENERATED FILES:")
print(f"1. submission.csv - Main submission file")
print(f"2. best_model.pkl - Trained model for deployment")
print(f"3. feature_importance.csv - Feature importance rankings")
print(f"4. feature_importance.png - Visualization")
print(f"5. feature_names.txt - List of features used")

print(f"\n🚀 NEXT STEPS:")
print(f"1. Submit 'submission.csv' to the competition platform")
print(f"2. Fine-tune hyperparameters for better performance")
print(f"3. Experiment with different feature combinations")
print(f"4. Implement the ROI calculator in production")

print("\n" + "=" * 80)
print("PROJECT COMPLETE! 🎉")
print("=" * 80)