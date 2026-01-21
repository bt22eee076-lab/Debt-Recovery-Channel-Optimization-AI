import pandas as pd 
import os

# List all files in your directory
print("Files in directory:")
for file in os.listdir('.'):
    if file.endswith('.csv'):
        print(f"- {file}")

print("\n" + "="*50)
print("Let's examine each file structure...")
print("="*50)

# Check each CSV file
files = ['train.csv', 'test.csv', 'AI_sms_callback.csv', 'call_placed.csv', 
         'metaData.csv', 'mobile_app_data.csv', 'whatsapp_activity.csv',
         'teleco_call_back.csv', 'sample_submission.csv']

for file in files:
    if os.path.exists(file):
        print(f"\n📊 {file}:")
        df = pd.read_csv(file, nrows=5)  # Read first 5 rows
        print(f"   Shape: {df.shape}")
        print(f"   Columns: {list(df.columns)}")
        print(f"   Sample data:")
        print(df.head())
    else:
        print(f"\n❌ {file} not found")