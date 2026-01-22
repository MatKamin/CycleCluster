import pandas as pd
import numpy as np
import joblib

# --- CONFIGURATION ---
MODEL_FILE = "../models/gmm_model.pkl"

# --- RE-DEFINE CLASS (Required for loading) ---
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
class ClusterEngine:
    def __init__(self, n_components=10):
        self.n_components = n_components
        self.model = GaussianMixture(n_components=n_components, random_state=42)
        self.scaler = StandardScaler()
        self.cluster_names = {}

def inspect():
    print(f"Loading {MODEL_FILE}...")
    try:
        engine = joblib.load(MODEL_FILE)
    except FileNotFoundError:
        print("Model not found!")
        return

    # 1. Get the Cluster Centers (Means)
    means = engine.model.means_
    
    # 2. Inverse Transform to get REAL values (km/h, %, etc.) instead of scaled numbers
    real_means = engine.scaler.inverse_transform(means)
    
    # 3. Define the column names (Must match training order)
    feature_cols = [
        'avg_speed', 'max_speed', 'std_speed_var', 
        'weekend_ratio', 'night_ride_ratio', 'peak_hour_ratio', 
        'vibration_index', 'stop_ratio',
        'rain_ride_ratio', 'cold_ride_ratio',
        'cornering_intensity'
    ]
    
    # 4. Print Table
    print("\n--- AI INTERNAL CLUSTER DEFINITIONS ---")
    header = f"{'ID':<3} | {'Name':<20} | {'Speed':<6} | {'Var':<5} | {'Wknd':<5} | {'Rain%':<5}"
    print(header)
    print("-" * len(header))
    
    for i in range(engine.n_components):
        name = engine.cluster_names.get(i, "Unknown")
        row = real_means[i]
        
        # Extract key metrics for debugging
        speed = round(row[0], 1)      # avg_speed
        var = round(row[2], 1)        # std_speed_var
        wknd = round(row[3], 2)       # weekend_ratio
        rain = round(row[8], 2)       # rain_ride_ratio
        
        print(f"{i:<3} | {name:<20} | {speed:<6} | {var:<5} | {wknd:<5} | {rain:<5}")

if __name__ == "__main__":
    inspect()