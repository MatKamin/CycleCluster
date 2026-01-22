
import pandas as pd
import json
import os
import sys

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
JSON_DB = os.path.join(DATA_DIR, 'trip_database.json')
CSV_FEATURES = os.path.join(DATA_DIR, 'user_features.csv')

def merge_data():
    print(f"Merging simulated data from {JSON_DB}...")
    
    # 1. Load JSON Data
    if not os.path.exists(JSON_DB):
        print("No trip database found. Skipping merge.")
        return

    try:
        with open(JSON_DB, 'r') as f:
            db_data = json.load(f)
    except:
        print("Failed to load trip database. Skipping.")
        return

    # 2. Extract Features
    new_rows = []
    for entry in db_data:
        if 'trainingFeatures' in entry:
            f = entry['trainingFeatures']
            row = f.copy()
            row['user_id'] = entry['userId'] # Add ID for reference
            new_rows.append(row)
            
    if not new_rows:
        print("No training features found in DB (older data?). Skipping.")
        return
        
    print(f"Found {len(new_rows)} new simulated profiles.")
    
    # 3. Load Existing CSV
    if os.path.exists(CSV_FEATURES):
        df_csv = pd.read_csv(CSV_FEATURES)
    else:
        print("Warning: user_features.csv not found. Creating new from simulation only.")
        df_csv = pd.DataFrame() # Empty
        
    # 4. Append with Deduplication (Fix for User Request)
    df_new = pd.DataFrame(new_rows)
    
    # Ensure user_id column exists
    if 'user_id' in df_csv.columns:
        # Remove existing rows for the users we are about to update
        new_ids = set(df_new['user_id'].unique())
        initial_len = len(df_csv)
        df_csv = df_csv[~df_csv['user_id'].isin(new_ids)]
        removed = initial_len - len(df_csv)
        if removed > 0:
            print(f"Removed {removed} outdated profiles (overwriting with new simulation data).")
    
    # Align columns
    combined_df = pd.concat([df_csv, df_new], ignore_index=True)
    
    # 5. Save
    combined_df.to_csv(CSV_FEATURES, index=False)
    print(f"Successfully merged. Total profiles: {len(combined_df)}")

if __name__ == "__main__":
    merge_data()
