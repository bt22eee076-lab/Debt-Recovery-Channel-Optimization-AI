import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Set display options
pd.set_option('display.max_columns', None)

# Check available styles and use seaborn-v0_8 if available, else default
available_styles = plt.style.available
if 'seaborn-v0_8' in available_styles:
    plt.style.use('seaborn-v0_8')
elif 'seaborn' in available_styles:
    plt.style.use('seaborn')
else:
    plt.style.use('default')
    print("⚠️ Using default matplotlib style")

print("=" * 80)
print("DEBT RECOVERY CHANNEL OPTIMIZATION - COMPREHENSIVE DATA ANALYSIS")
print("=" * 80)

# 1. LOAD ALL DATA
print("\n1️⃣ LOADING DATA...")

# Load core files
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
meta = pd.read_csv('metaData.csv')

# Load interaction files
call_human = pd.read_csv('call_placed.csv')
call_bot = pd.read_csv('teleco_call_back.csv')
whatsapp = pd.read_csv('whatsapp_activity.csv')
sms = pd.read_csv('AI_sms_callback.csv')
field = pd.read_csv('mobile_app_data.csv')

print(f"✅ Data loaded:")
print(f"   Train: {train.shape}")
print(f"   Test: {test.shape}")
print(f"   Metadata: {meta.shape}")
print(f"   Human Calls: {call_human.shape}")
print(f"   Bot Calls: {call_bot.shape}")
print(f"   WhatsApp: {whatsapp.shape}")
print(f"   SMS: {sms.shape}")
print(f"   Field Visits: {field.shape}")

# 2. EXPLORE TRAIN DATA
print("\n" + "="*80)
print("2️⃣ TRAIN DATA ANALYSIS")
print("="*80)

print("\n📊 Target Distribution:")
print(train['TARGET'].describe())
print(f"\n📈 Target Stats: Mean={train['TARGET'].mean():.3f}, Std={train['TARGET'].std():.3f}")

print("\n🎯 Suggested Action Distribution:")
action_counts = train['suggested_action'].value_counts()
print(action_counts)
print(f"\nAction Proportions:")
print((action_counts / len(train) * 100).round(1))

# Check if lead_code in train exists in metadata
train_leads = set(train['lead_code'])
meta_leads = set(meta['lead_code'])
print(f"\n🔗 Train leads in metadata: {len(train_leads.intersection(meta_leads))}/{len(train_leads)}")

# 3. EXPLORE METADATA
print("\n" + "="*80)
print("3️⃣ CUSTOMER METADATA ANALYSIS")
print("="*80)

print("\n💰 Total Due Amount:")
print(meta['total_due'].describe())

print("\n📅 DPD (Days Past Due) Buckets:")
print(meta['dpd_bucket'].value_counts())

print("\n📍 State Distribution (Top 10):")
print(meta['state'].value_counts().head(10))

# 4. ACTION-SPECIFIC FEATURES
print("\n" + "="*80)
print("4️⃣ ACTION-SPECIFIC INTERACTION ANALYSIS")
print("="*80)

# Human Calls Analysis
print("\n📞 HUMAN CALLS:")
print(f"Total calls: {len(call_human)}")
print(f"Unique leads contacted: {call_human['lead_code'].nunique()}")
print(f"\nCall Dispositions:")
print(call_human['disposition'].value_counts())
print(f"\nCall Duration Stats:")
print(call_human['duration'].describe())

# Bot Calls Analysis
print("\n🤖 BOT CALLS:")
print(f"Total bot calls: {len(call_bot)}")
print(f"Unique leads: {call_bot['lead_code'].nunique()}")
print(f"\nBot Dispositions:")
print(call_bot['disposition'].value_counts())

# WhatsApp Analysis
print("\n💬 WHATSAPP ACTIVITY:")
print(f"Total messages: {len(whatsapp)}")
print(f"Unique leads: {whatsapp['lead_code'].nunique()}")
print(f"\nMessage Status:")
print(whatsapp['status'].value_counts())
print(f"\nRead Rate: {(whatsapp['status'] == 'READ').sum() / len(whatsapp) * 100:.1f}%")

# Field Visits Analysis  
print("\n📍 FIELD VISITS:")
print(f"Total visits: {len(field)}")
print(f"Unique leads: {field['lead_code'].nunique()}")
print(f"\nVisit Results:")
print(field['result'].value_counts())

# 5. MERGE TRAIN WITH METADATA
print("\n" + "="*80)
print("5️⃣ COMBINED DATA ANALYSIS")
print("="*80)

train_full = train.merge(meta, on='lead_code', how='left')
print(f"Merged train shape: {train_full.shape}")

# Analyze by action type
print("\n📊 Target by Suggested Action:")
action_stats = train_full.groupby('suggested_action')['TARGET'].agg(['mean', 'std', 'count'])
print(action_stats)

print("\n💰 Total Due by Action Type:")
due_stats = train_full.groupby('suggested_action')['total_due'].agg(['mean', 'median'])
print(due_stats)

print("\n📅 DPD Bucket Distribution by Action:")
dpd_action = pd.crosstab(train_full['suggested_action'], train_full['dpd_bucket'], normalize='index') * 100
print(dpd_action.round(1))

# 6. CREATE INITIAL VISUALIZATIONS
print("\n" + "="*80)
print("6️⃣ DATA VISUALIZATION")
print("="*80)

# Create visualizations
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# 1. Target Distribution
axes[0, 0].hist(train['TARGET'], bins=30, edgecolor='black', alpha=0.7)
axes[0, 0].set_title('Target (P_pay) Distribution')
axes[0, 0].set_xlabel('Payment Probability')
axes[0, 0].set_ylabel('Frequency')

# 2. Action Distribution
action_counts.plot(kind='bar', ax=axes[0, 1], color='skyblue')
axes[0, 1].set_title('Suggested Action Distribution')
axes[0, 1].set_xlabel('Action Type')
axes[0, 1].tick_params(axis='x', rotation=45)

# 3. Total Due Distribution
axes[0, 2].hist(meta['total_due'], bins=50, edgecolor='black', alpha=0.7, log=True)
axes[0, 2].set_title('Total Due Amount Distribution (log scale)')
axes[0, 2].set_xlabel('Amount Due')
axes[0, 2].set_ylabel('Frequency (log)')

# 4. Average Target by Action
action_stats['mean'].plot(kind='bar', ax=axes[1, 0], color='lightgreen')
axes[1, 0].set_title('Average Payment Probability by Action')
axes[1, 0].set_xlabel('Action Type')
axes[1, 0].set_ylabel('Average P_pay')
axes[1, 0].tick_params(axis='x', rotation=45)

# 5. DPD Bucket Distribution
dpd_counts = meta['dpd_bucket'].value_counts()
dpd_counts.plot(kind='bar', ax=axes[1, 1], color='salmon')
axes[1, 1].set_title('Days Past Due Bucket Distribution')
axes[1, 1].set_xlabel('DPD Bucket')
axes[1, 1].set_ylabel('Count')

# 6. Correlation Heatmap (numeric columns)
numeric_cols = ['TARGET', 'total_due']
corr_data = train_full[numeric_cols].copy()
# Convert dpd_bucket to numeric for correlation
dpd_mapping = {'0-30': 15, '30-60': 45, '60-90': 75, '90+': 105}
corr_data['dpd_numeric'] = train_full['dpd_bucket'].map(dpd_mapping)

corr_matrix = corr_data.corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
            ax=axes[1, 2], square=True, fmt='.2f')
axes[1, 2].set_title('Feature Correlation Heatmap')

plt.tight_layout()
plt.savefig('data_analysis_summary.png', dpi=150, bbox_inches='tight')
print("✅ Visualizations saved as 'data_analysis_summary.png'")

# 7. KEY INSIGHTS
print("\n" + "="*80)
print("7️⃣ INITIAL INSIGHTS & NEXT STEPS")
print("="*80)

print("\n🔍 KEY FINDINGS:")
print("1. Target variable ranges 0-1 (payment probability)")
print(f"2. {len(train)} training samples with 4 action types")
print(f"3. Human calls are most frequent action: {action_counts.get('ACTION_HUMAN_CALL', 0)}")
print(f"4. Field visits have highest average due: ₹{due_stats.loc['ACTION_FIELD', 'mean']:,.0f}")
print(f"5. Bot calls have lowest average P_pay: {action_stats.loc['ACTION_BOT', 'mean']:.3f}")

print("\n🚀 NEXT STEPS:")
print("1. Merge all interaction data with train/test")
print("2. Create features from interaction history")
print("3. Handle missing values and encode categorical variables")
print("4. Build ML model to predict P_pay")
print("5. Calculate ROI using the formula")

print("\n📝 FEATURE ENGINEERING IDEAS:")
print("  - Interaction counts per channel")
print("  - Success rates per channel (answered calls, read messages)")
print("  - Time since last interaction")
print("  - Geographic features from field visits")
print("  - Payment history patterns")
print("  - DPD bucket impact on channel effectiveness")

print("\n✅ Analysis complete! Check 'data_analysis_summary.png' for visualizations.")