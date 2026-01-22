import pandas as pd
import numpy as np
import joblib
import random
from datetime import datetime, timedelta
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))


# ==========================================
# 1. CENTRAL CONFIGURATION (ALL 10 PERSONAS)
# ==========================================
MODEL_FILE = "../models/gmm_model.pkl"
START_DATE = datetime(2025, 10, 6) # Start on a Monday

USER_MIX_CONFIG = {
    
    "Commuter_Trips": {
        "count": 10, "speed_avg": 19.0, "speed_var": 2.5, "acc_base": 1.0, "acc_var": 0.05,
        "gyro_var": 0.1, # Low cornering
        "stops_prob": 0.25, "rain_prob": 0.30, "start_hour": 8, "day_type": "weekday", "temp_base": 12
    },
    "Sport_Road_Trips": {
        "count": 10, "speed_avg": 32.0, "speed_var": 4.0, "acc_base": 1.0, "acc_var": 0.05,
        "gyro_var": 2.5, # HIGH cornering
        "stops_prob": 0.01, "rain_prob": 0.05, "start_hour": 10, "day_type": "weekend", "temp_base": 20
    },
    "Occasional_Trips": {
        "count": 10, "speed_avg": 15.0, "speed_var": 4.0, "acc_base": 1.0, "acc_var": 0.05,
        "gyro_var": 0.5,
        "stops_prob": 0.15, "rain_prob": 0.0, "start_hour": 14, "day_type": "weekend", "temp_base": 18
    },
    "MTB_Trips": {
        "count": 10, "speed_avg": 14.0, "speed_var": 7.0, "acc_base": 1.25, "acc_var": 0.40,
        "gyro_var": 3.0, # ERRATIC cornering
        "stops_prob": 0.05, "rain_prob": 0.10, "start_hour": 14, "day_type": "weekend", "temp_base": 15
    },
    "E_Bike_Trips": {
        "count": 10, "speed_avg": 24.0, "speed_var": 1.0, "acc_base": 1.0, "acc_var": 0.05,
        "gyro_var": 0.2, # Steady
        "stops_prob": 0.02, "rain_prob": 0.20, "start_hour": 17, "day_type": "any", "temp_base": 15
    },
    "Urban_Trips": {
        "count": 10, "speed_avg": 12.0, "speed_var": 5.0, "acc_base": 1.0, "acc_var": 0.05,
        "gyro_var": 0.8,
        "stops_prob": 0.45, "rain_prob": 0.30, "start_hour": 12, "day_type": "weekday", "temp_base": 15
    },
    "Safety_Trips": {
        "count": 10, "speed_avg": 8.0, "speed_var": 1.5, "acc_base": 1.0, "acc_var": 0.05,
        "gyro_var": 0.05, # No lean
        "stops_prob": 0.10, "rain_prob": 0.10, "start_hour": 10, "day_type": "any", "temp_base": 20
    },
    "Fair_Weather_Trips": {
        "count": 10, "speed_avg": 20.0, "speed_var": 4.0, "acc_base": 1.0, "acc_var": 0.05,
        "gyro_var": 0.5,
        "stops_prob": 0.05, "rain_prob": 0.0, "start_hour": 11, "day_type": "weekend", "temp_base": 22
    },
    "Night_Rider_Trips": {
        "count": 10, "speed_avg": 22.0, "speed_var": 4.0, "acc_base": 1.0, "acc_var": 0.05,
        "gyro_var": 0.5,
        "stops_prob": 0.05, "rain_prob": 0.0, "start_hour": 23, "day_type": "any", "temp_base": 8
    },
    "Strava_Hunter_Trips": {
        "count": 10, "speed_avg": 34.0, "speed_var": 12.0, "acc_base": 1.0, "acc_var": 0.05,
        "gyro_var": 3.0,
        "stops_prob": 0.01, "rain_prob": 0.10, "start_hour": 6, "day_type": "any", "temp_base": 15
    }
}

# ==========================================
# 2. CORE LOGIC
# ==========================================

class ClusterEngine:
    def __init__(self, n_components=10):
        self.n_components = n_components
        self.model = GaussianMixture(n_components=n_components, random_state=42)
        self.scaler = StandardScaler()
        self.cluster_names = {} 

def _get_day_offset(day_type, trip_index):
    base_week = (trip_index // 7) * 7
    if day_type == "weekday": return base_week + (trip_index % 5)
    elif day_type == "weekend": return base_week + 5 + (trip_index % 2)
    else: return trip_index 

def _make_trip(config, trip_index):
    rows = []
    is_rain = 1 if random.random() < config['rain_prob'] else 0
    temp = config['temp_base'] - 5 if is_rain else config['temp_base']
    day_offset = _get_day_offset(config['day_type'], trip_index)
    base_time = START_DATE + timedelta(days=day_offset) + timedelta(hours=config['start_hour'])
    
    for sec in range(60):
        if random.random() < config['stops_prob']:
            speed = 0.0
        else:
            speed = max(0, np.random.normal(config['speed_avg'], config['speed_var']))
        
        acc = np.random.normal(config['acc_base'], config['acc_var'])
        gyro_v = config.get('gyro_var', 0.1)
        gyro_x = np.random.normal(0, gyro_v)
        gyro_y = np.random.normal(0, gyro_v)
        gyro_z = np.random.normal(0, gyro_v)
        
        rows.append({
            "timestamp": base_time + timedelta(seconds=sec),
            "gps_speed_kmh": speed,
            "acc_x": np.random.normal(0, config['acc_var']), 
            "acc_y": np.random.normal(0, config['acc_var']),
            "acc_z": acc,
            "gyro_x": gyro_x, "gyro_y": gyro_y, "gyro_z": gyro_z,
            "gps_lat": 48.20 + (np.random.normal(0, 0.01)),
            "gps_lon": 16.37 + (np.random.normal(0, 0.01)),
            "weather_temp_c": temp, "weather_rain": is_rain
        })
    return pd.DataFrame(rows)

def calculate_single_trip_features(trip_df):
    trip_df['timestamp'] = pd.to_datetime(trip_df['timestamp'])
    trip_df['hour'] = trip_df['timestamp'].dt.hour
    trip_df['day_of_week'] = trip_df['timestamp'].dt.dayofweek
    trip_df['is_weekend'] = trip_df['day_of_week'] >= 5
    
    def get_time_cat(h): return 'night' if h >= 22 or h < 5 else ('peak' if h in [7,8,9,16,17,18] else 'off_peak')
    trip_df['time_cat'] = trip_df['hour'].apply(get_time_cat)

    total = len(trip_df)
    gyro_mag = np.sqrt(trip_df['gyro_x']**2 + trip_df['gyro_y']**2 + trip_df['gyro_z']**2)
    
    features = {
        'avg_speed': trip_df['gps_speed_kmh'].mean(),
        'max_speed': trip_df['gps_speed_kmh'].max(),
        'std_speed_var': trip_df['gps_speed_kmh'].std(),
        'weekend_ratio': trip_df['is_weekend'].sum() / total,
        'night_ride_ratio': (trip_df['time_cat'] == 'night').sum() / total,
        'peak_hour_ratio': (trip_df['time_cat'] == 'peak').sum() / total,
        'vibration_index': trip_df['acc_z'].std(),
        'stop_ratio': (trip_df['gps_speed_kmh'] < 3).sum() / total,
        'rain_ride_ratio': trip_df['weather_rain'].sum() / total,
        'cold_ride_ratio': (trip_df['weather_temp_c'] < 15).sum() / total,
        'cornering_intensity': gyro_mag.mean()
    }
    return pd.DataFrame([features])

if __name__ == "__main__":
    try:
        engine = joblib.load(MODEL_FILE)
        print(f"Loaded model from {MODEL_FILE}")
    except FileNotFoundError:
        print("Model not found. Run cluster_engine.py first."); exit()

    all_generated_trips = []
    print("\n--- Generating Trips based on Configuration ---")
    
    for category_name, params in USER_MIX_CONFIG.items():
        count = params['count']
        if count > 0:
            print(f"   -> Generating {count} trips for '{category_name}'...")
            for i in range(count):
                trip_df = _make_trip(params, i)
                all_generated_trips.append(trip_df)
                
    random.shuffle(all_generated_trips)
    total_trips = len(all_generated_trips)
    
    results_tally = {}
    print(f"\n{'#':<3} | {'AvgSpd':<6} | {'Vib':<5} | {'Rain':<4} | {'StartHr':<7} | {'Prediction'}")
    print("-" * 60)
    
    for i, trip_df in enumerate(all_generated_trips):
        feats = calculate_single_trip_features(trip_df)
        cols = ['avg_speed', 'max_speed', 'std_speed_var', 'weekend_ratio', 'night_ride_ratio', 
                'peak_hour_ratio', 'vibration_index', 'stop_ratio', 'rain_ride_ratio', 'cold_ride_ratio', 'cornering_intensity']
        X_scaled = engine.scaler.transform(feats[cols])
        
        hard_label_id = engine.model.predict(X_scaled)[0]
        persona_name = engine.cluster_names.get(hard_label_id, f"ID_{hard_label_id}")
        results_tally[persona_name] = results_tally.get(persona_name, 0) + 1
        
        if (i+1) % max(1, total_trips // 20) == 0:
            spd = round(feats['avg_speed'][0], 1)
            vib = round(feats['vibration_index'][0], 2)
            rain = "YES" if feats['rain_ride_ratio'][0] > 0 else "NO"
            hr = trip_df['timestamp'].dt.hour.iloc[0]
            print(f"{i+1:<3} | {spd:<6} | {vib:<5} | {rain:<4} | {hr:<7} | {persona_name}")

    print("\n" + "="*35)
    print("FINAL USER PROFILE COMPOSITION")
    print("="*35)
    sorted_res = sorted(results_tally.items(), key=lambda x: x[1], reverse=True)
    for persona, count in sorted_res:
        percentage = (count / total_trips) * 100
        print(f"{persona:<25}: {percentage:.1f}% ({count} trips)")