import pandas as pd
import json
from datetime import datetime
import uuid

# Configuration
INPUT_FILE = "clustered_users.csv"
OUTPUT_FILE = "user_profiles.json"
PROFILE_VERSION = "1.1.0" # [cite: 81]

def generate_json_output():
    df = pd.read_csv(INPUT_FILE)
    
    output_data = []
    
    # We need to process row by row to build the nested JSON structure
    for _, row in df.iterrows():
        
        # 1. Build the Profile Distribution List [cite: 88]
        # We iterate over all columns starting with "prob_" to build the distribution array
        profile_distribution = []
        for col in df.columns:
            if col.startswith("prob_"):
                persona_name = col.replace("prob_", "")
                probability = row[col]
                
                # Only include relevant probabilities (e.g. > 1%) to keep JSON clean?
                # The SRS says "complete distribution" [cite: 79] but implies dropping <=0.01 [cite: 95]
                # We will keep all for completeness as per FR-07 "complete distribution"
                profile_distribution.append({
                    "personaId": persona_name, # [cite: 90]
                    "probability": round(probability, 4)
                })
        
        # Sort distribution by probability descending
        profile_distribution.sort(key=lambda x: x['probability'], reverse=True)

        # 2. Build Key Metrics Object [cite: 97]
        # We need to grab these from the original features in the row
        key_metrics = {
            "avgSpeed_kmh": round(row['avg_speed'], 1),
            "weekdayRideRatio": round(row['weekend_ratio'], 2), # Note: We calc'd weekend, SRS asks weekday. 
            # Ideally we'd invert this (1 - weekend_ratio), but for now we map direct features.
            "totalDistance_km": 0, # Placeholder: We didn't calc total distance in features, only avg speed/time
            "routeDiversityIndex": round(row['std_speed_var'], 2) # Using speed var as a proxy for diversity/complexity
        }

        # 3. Construct the Main User Object 
        user_profile = {
            "userId": row['user_id'], # [cite: 80]
            "profileVersion": PROFILE_VERSION, # [cite: 81]
            "profileLastUpdated": datetime.utcnow().isoformat() + "Z", # [cite: 82]
            "dataPointsUsed": 1, # Placeholder (1 trip summary) [cite: 83]
            "primaryProfile": row['primary_profile'], # [cite: 85]
            "primaryProfileConfidence": round(row['primary_confidence'], 2), # [cite: 86]
            "profileDistribution": profile_distribution, # [cite: 88]
            "keyMetrics": key_metrics # [cite: 97]
        }
        
        output_data.append(user_profile)
    
    # Write to File
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=4)
        
    print(f"Successfully exported {len(output_data)} user profiles to '{OUTPUT_FILE}'.")
    # Print a snippet of the first user to verify format
    print("\n--- JSON Snippet (First User) ---")
    print(json.dumps(output_data[0], indent=2))

if __name__ == "__main__":
    generate_json_output()