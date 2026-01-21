import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("FEATURE ENGINEERING FOR DEBT RECOVERY OPTIMIZATION")
print("=" * 80)

# Install required package if not already installed
try:
    import category_encoders as ce
except ImportError:
    print("Installing category_encoders...")
    import subprocess
    subprocess.check_call(["pip", "install", "category_encoders"])
    import category_encoders as ce

# Load all data
print("\n📂 Loading data...")

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
meta = pd.read_csv('metaData.csv')
call_human = pd.read_csv('call_placed.csv')
call_bot = pd.read_csv('teleco_call_back.csv')
whatsapp = pd.read_csv('whatsapp_activity.csv')
sms = pd.read_csv('AI_sms_callback.csv')
field = pd.read_csv('mobile_app_data.csv')

print(f"✅ Data loaded. Train: {train.shape}, Test: {test.shape}")

# Combine train and test for consistent feature engineering
train['is_train'] = 1
test['is_train'] = 0
test['TARGET'] = np.nan  # Add placeholder for target

all_data = pd.concat([train, test], ignore_index=True)
print(f"📊 Combined data: {all_data.shape}")

# 1. BASIC FEATURES FROM METADATA
print("\n1️⃣ Creating basic metadata features...")

# Merge with metadata
all_data = all_data.merge(meta, on='lead_code', how='left')

# Convert DPD bucket to numeric
dpd_mapping = {'30-60': 45, '60-90': 75, '90-180': 135, '180+': 240}
all_data['dpd_numeric'] = all_data['dpd_bucket'].map(dpd_mapping)

# Log transform total_due (debt amounts often have skewed distributions)
all_data['log_total_due'] = np.log1p(all_data['total_due'])

# Debt ratio features
all_data['debt_per_dpd'] = all_data['total_due'] / (all_data['dpd_numeric'] + 1)
all_data['debt_bucket'] = pd.qcut(all_data['total_due'], q=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])

print(f"✅ Basic features created. Shape: {all_data.shape}")

# 2. INTERACTION HISTORY FEATURES
print("\n2️⃣ Creating interaction history features...")

# Helper function to aggregate interaction data
def create_interaction_features(main_df, interaction_df, group_col, new_col_prefix):
    """Create aggregated features from interaction data"""
    features = {}
    
    # Count interactions
    features[f'{new_col_prefix}_count'] = interaction_df.groupby(group_col).size()
    
    # For calls data
    if 'disposition' in interaction_df.columns:
        # Success rate (ANSWERED calls)
        answered = interaction_df[interaction_df['disposition'] == 'ANSWERED'].groupby(group_col).size()
        features[f'{new_col_prefix}_answered_count'] = answered
        features[f'{new_col_prefix}_answered_rate'] = answered / features[f'{new_col_prefix}_count']
        
        # Duration stats
        if 'duration' in interaction_df.columns:
            duration_stats = interaction_df.groupby(group_col)['duration'].agg(['mean', 'max', 'min', 'std']).fillna(0)
            for stat in ['mean', 'max', 'min', 'std']:
                features[f'{new_col_prefix}_duration_{stat}'] = duration_stats[stat]
    
    # For WhatsApp data
    if 'status' in interaction_df.columns:
        # Read rate
        read = interaction_df[interaction_df['status'] == 'READ'].groupby(group_col).size()
        features[f'{new_col_prefix}_read_count'] = read
        features[f'{new_col_prefix}_read_rate'] = read / features[f'{new_col_prefix}_count']
    
    # For field visit data
    if 'result' in interaction_df.columns:
        # Success rate (MET_CUSTOMER)
        met = interaction_df[interaction_df['result'] == 'MET_CUSTOMER'].groupby(group_col).size()
        features[f'{new_col_prefix}_met_customer_count'] = met
        features[f'{new_col_prefix}_met_customer_rate'] = met / features[f'{new_col_prefix}_count']
    
    # Convert to DataFrame
    features_df = pd.DataFrame(features).reset_index()
    features_df = features_df.rename(columns={group_col: 'lead_code'})
    
    return features_df

# Create features for each channel
print("   Creating human call features...")
human_features = create_interaction_features(all_data, call_human, 'lead_code', 'human_call')
all_data = all_data.merge(human_features, on='lead_code', how='left')

print("   Creating bot call features...")
bot_features = create_interaction_features(all_data, call_bot, 'lead_code', 'bot_call')
all_data = all_data.merge(bot_features, on='lead_code', how='left')

print("   Creating WhatsApp features...")
whatsapp_features = create_interaction_features(all_data, whatsapp, 'lead_code', 'whatsapp')
all_data = all_data.merge(whatsapp_features, on='lead_code', how='left')

print("   Creating SMS features...")
sms_features = create_interaction_features(all_data, sms, 'lead_code', 'sms')
all_data = all_data.merge(sms_features, on='lead_code', how='left')

print("   Creating field visit features...")
field_features = create_interaction_features(all_data, field, 'lead_code', 'field_visit')
all_data = all_data.merge(field_features, on='lead_code', how='left')

print(f"✅ Interaction features created. Shape: {all_data.shape}")

# 3. HANDLE MISSING VALUES IN INTERACTION FEATURES
print("\n3️⃣ Handling missing values in interaction features...")

# Fill NaN interaction counts with 0 (no interaction)
interaction_count_cols = [col for col in all_data.columns if '_count' in col]
for col in interaction_count_cols:
    all_data[col] = all_data[col].fillna(0)

# Fill NaN rates with 0 (no success)
rate_cols = [col for col in all_data.columns if '_rate' in col]
for col in rate_cols:
    all_data[col] = all_data[col].fillna(0)

# Fill other NaN values
duration_cols = [col for col in all_data.columns if 'duration' in col]
for col in duration_cols:
    all_data[col] = all_data[col].fillna(0)

print(f"✅ Missing values handled. Remaining nulls: {all_data.isnull().sum().sum()}")

# 4. CROSS-CHANNEL FEATURES
print("\n4️⃣ Creating cross-channel features...")

# Total interactions across all channels
interaction_cols = ['human_call_count', 'bot_call_count', 'whatsapp_count', 'sms_count', 'field_visit_count']
all_data['total_interactions'] = all_data[interaction_cols].sum(axis=1)

# Success rate across channels (handle cases where no interactions)
success_cols = []
if 'human_call_answered_rate' in all_data.columns:
    success_cols.append('human_call_answered_rate')
if 'whatsapp_read_rate' in all_data.columns:
    success_cols.append('whatsapp_read_rate')
if 'field_visit_met_customer_rate' in all_data.columns:
    success_cols.append('field_visit_met_customer_rate')

if success_cols:
    all_data['overall_success_rate'] = all_data[success_cols].mean(axis=1)
else:
    all_data['overall_success_rate'] = 0

# Channel preference (most used channel) - handle cases with all zeros
channel_counts = all_data[['human_call_count', 'bot_call_count', 'whatsapp_count', 'field_visit_count']].copy()

# Replace any remaining NaN with 0
channel_counts = channel_counts.fillna(0)

# Find preferred channel (handle cases where all counts are 0)
def get_preferred_channel(row):
    if row.sum() == 0:
        return 'no_interaction'
    else:
        max_idx = row.idxmax()
        return max_idx.replace('_count', '')

all_data['preferred_channel'] = channel_counts.apply(get_preferred_channel, axis=1)

# Interaction density (interactions per day of delinquency)
all_data['interaction_density'] = all_data['total_interactions'] / (all_data['dpd_numeric'] + 1)

print(f"✅ Cross-channel features created. Shape: {all_data.shape}")

# 5. ACTION-SPECIFIC FEATURES
print("\n5️⃣ Creating action-specific features...")

# Encode suggested_action
all_data['action_encoded'] = all_data['suggested_action'].map({
    'ACTION_BOT': 0,
    'ACTION_DIGITAL': 1,
    'ACTION_FIELD': 2,
    'ACTION_HUMAN_CALL': 3
})

# Action-cost mapping (from business problem)
action_costs = {
    'ACTION_BOT': 10,  # Estimated cost
    'ACTION_DIGITAL': 1,  # WhatsApp/SMS
    'ACTION_FIELD': 150,  # Field visit
    'ACTION_HUMAN_CALL': 50  # Human agent
}
all_data['action_cost'] = all_data['suggested_action'].map(action_costs)

print(f"✅ Action-specific features created. Shape: {all_data.shape}")

# 6. HANDLE REMAINING MISSING VALUES
print("\n6️⃣ Handling remaining missing values...")

# Fill any remaining NaN in numeric columns with median
numeric_cols = all_data.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    if col != 'TARGET':  # Don't fill target
        if all_data[col].isnull().any():
            all_data[col] = all_data[col].fillna(all_data[col].median())

# Fill categorical with mode
categorical_cols = all_data.select_dtypes(include=['object']).columns
for col in categorical_cols:
    if col not in ['lead_code', 'suggested_action']:  # These should never be null
        if all_data[col].isnull().any():
            mode_val = all_data[col].mode()[0] if not all_data[col].mode().empty else 'Unknown'
            all_data[col] = all_data[col].fillna(mode_val)

print(f"✅ All missing values handled. Remaining nulls: {all_data.isnull().sum().sum()}")

# 7. ENCODE CATEGORICAL VARIABLES
print("\n7️⃣ Encoding categorical variables...")

# One-hot encode state
state_dummies = pd.get_dummies(all_data['state'], prefix='state', drop_first=True)
all_data = pd.concat([all_data, state_dummies], axis=1)

# Target encode dpd_bucket and debt_bucket (using train data only)
for col in ['dpd_bucket', 'debt_bucket', 'preferred_channel']:
    if col in all_data.columns:
        # Calculate mean target by category (for train data only)
        train_mask = all_data['is_train'] == 1
        if train_mask.any():
            train_data = all_data[train_mask]
            if 'TARGET' in train_data.columns:
                encoding_map = train_data.groupby(col)['TARGET'].mean().to_dict()
                all_data[f'{col}_encoded'] = all_data[col].map(encoding_map)
                # Fill NaN with overall mean
                overall_mean = train_data['TARGET'].mean() if not train_data.empty else 0.5
                all_data[f'{col}_encoded'] = all_data[f'{col}_encoded'].fillna(overall_mean)

print(f"✅ Categorical variables encoded. Shape: {all_data.shape}")

# 8. FINAL FEATURE SELECTION
print("\n8️⃣ Selecting final features...")

# Drop original categorical columns and identifiers
columns_to_drop = ['lead_code', 'state', 'dpd_bucket', 'debt_bucket', 
                   'preferred_channel']

# Keep only if they exist
columns_to_drop = [col for col in columns_to_drop if col in all_data.columns]
all_data = all_data.drop(columns=columns_to_drop)

# Separate back into train and test
train_final = all_data[all_data['is_train'] == 1].drop('is_train', axis=1)
test_final = all_data[all_data['is_train'] == 0].drop(['is_train', 'TARGET'], axis=1)

print(f"✅ Final features selected.")
print(f"   Train shape: {train_final.shape}")
print(f"   Test shape: {test_final.shape}")

# 9. SAVE PROCESSED DATA
print("\n9️⃣ Saving processed data...")

train_final.to_csv('train_processed.csv', index=False)
test_final.to_csv('test_processed.csv', index=False)

print("✅ Processed data saved:")
print(f"   train_processed.csv: {train_final.shape}")
print(f"   test_processed.csv: {test_final.shape}")

# 10. FEATURE IMPORTANCE ANALYSIS (Quick check)
print("\n🔟 Quick feature importance check...")

# Separate features and target
if 'TARGET' in train_final.columns:
    X = train_final.drop(['id', 'TARGET', 'suggested_action'], axis=1, errors='ignore')
    y = train_final['TARGET']
    
    # Check for any remaining NaN
    if X.isnull().sum().sum() > 0:
        print(f"⚠️  Warning: {X.isnull().sum().sum()} NaN values remaining in features")
        X = X.fillna(X.median())
    
    # Quick correlation with target
    try:
        correlations = X.corrwith(y).abs().sort_values(ascending=False)
        print("\n📊 Top 10 features correlated with target:")
        for i, (feature, corr) in enumerate(correlations.head(10).items(), 1):
            print(f"   {i:2d}. {feature:30s}: {corr:.4f}")
    except Exception as e:
        print(f"⚠️  Could not calculate correlations: {e}")
else:
    print("⚠️  Target column not found in train_final")

print("\n" + "=" * 80)
print("FEATURE ENGINEERING COMPLETE!")
print("=" * 80)
print("\n🎯 NEXT STEP: BUILD ML MODEL")
print("\nAvailable files for modeling:")
print("1. train_processed.csv - Training data with all features")
print("2. test_processed.csv - Test data ready for prediction")
print("3. sample_submission.csv - Submission format")
print("\nRun: python model_training.py")