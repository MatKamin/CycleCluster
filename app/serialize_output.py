import pandas as pd
import json
from datetime import datetime
import uuid
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Configuration
INPUT_FILE = "../data/clustered_users.csv"
OUTPUT_FILE = "../data/user_profiles.json"
PROFILE_VERSION = "1.1.0"

def generate_json_output():
    df = pd.read_csv(INPUT_FILE)
    
    output_data = []
    
    for _, row in df.iterrows():
        profile_distribution = []
        for col in df.columns:
            if col.startswith("prob_"):
                persona_name = col.replace("prob_", "")
                probability = row[col]
                
                # Only include relevant probabilities (e.g. > 1%) to keep JSON clean?
                profile_distribution.append({
                    "personaId": persona_name,
                    "probability": round(probability, 4)
                })
        
        # Sort distribution by probability descending
        profile_distribution.sort(key=lambda x: x['probability'], reverse=True)

        # 2. Build Key Metrics Object
        key_metrics = {
            "avgSpeed_kmh": round(row['avg_speed'], 1),
            "weekdayRideRatio": round(row['weekend_ratio'], 2),
            "totalDistance_km": round(row.get('total_dist_km', 0), 2),
            "routeDiversityIndex": round(row['std_speed_var'], 2)
        }

        # 3. Construct the Main User Object 
        user_profile = {
            "userId": row['user_id'],
            "profileVersion": PROFILE_VERSION,
            "profileLastUpdated": datetime.utcnow().isoformat() + "Z",
            "dataPointsUsed": 1,
            "primaryProfile": row['primary_profile'],
            "primaryProfileConfidence": round(row['primary_confidence'], 2),
            "profileDistribution": profile_distribution,
            "keyMetrics": key_metrics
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