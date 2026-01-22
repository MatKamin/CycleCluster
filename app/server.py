import os
import sys
import json # NEW

# Ensure we run in the app directory so relative paths (../models) work
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import threading # Force Reload 2
import subprocess
import pandas as pd
import numpy as np
import joblib
import holidays # NEW
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS

# --- IMPORT CLASS DEFINITION ---
# Essential for unpickling the model, but we won't use its internal logic for weighting
from cluster_engine_actual import ClusterEngine 

# --- CONFIGURATION ---
MODEL_FILE = "../models/gmm_model.pkl"
DATA_FILE = "../data/clustered_users.csv"
TRIP_DB_FILE = "../data/trip_database.json" # NEW
PROFILE_VERSION = "1.1.0"

app = Flask(__name__)
CORS(app) 

engine = None

def load_trip_db():
    if not os.path.exists(TRIP_DB_FILE):
        return []
    try:
        with open(TRIP_DB_FILE, 'r') as f:
            return json.load(f)
    except:
        return []

def save_trip_db(data):
    with open(TRIP_DB_FILE, 'w') as f:
        json.dump(data, f, indent=4)

def load_model():
    """Loads the trained AI model from disk."""
    global engine
    try:
        engine = joblib.load(MODEL_FILE)
        print(f"Server: Model loaded. Components: {engine.n_components}")
    except FileNotFoundError:
        print("Server: Model not found! Please run 'main.py' first.")

def calculate_features_from_waypoints(trips_data):
    """
    Turns raw JSON waypoints into the 11-dimensional feature vector.
    """
    all_rows = []
    
    for trip in trips_data:
        for point in trip['waypoints']:
            # Weather (Use provided or fallback to mock)
            if 'weatherRain' in point:
                is_rain = int(point['weatherRain'])
                temp = int(point.get('weatherTemp', 20))
            else:
                is_rain = 1 if np.random.random() < 0.3 else 0
                temp = np.random.randint(10, 25)
                if is_rain: temp -= 5
            
            all_rows.append({
                'timestamp': point['timestamp'],
                'gps_speed_kmh': point.get('gpsSpeedKmh', 0),
                'acc_x': point.get('accelerometerX', 0.0), # NEW
                'acc_y': point.get('accelerometerY', 0.0), # NEW
                'acc_z': point.get('accelerometerZ', 1.0),
                'gyro_x': point.get('gyroX', 0),
                'gyro_y': point.get('gyroY', 0),
                'gyro_z': point.get('gyroZ', 0),
                'gps_lat': point.get('gpsLat', point.get('latitude', 0.0)),
                'gps_lon': point.get('gpsLon', point.get('longitude', 0.0)),
                'weather_rain': is_rain,
                'weather_temp_c': temp
            })
            
    df = pd.DataFrame(all_rows)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    
    # Holiday Detection
    at_holidays = holidays.Austria()
    df['is_weekend'] = (df['day_of_week'] >= 5) | (df['timestamp'].dt.date.apply(lambda x: x in at_holidays))
    
    def get_time_cat(h): 
        return 'night' if h >= 22 or h < 5 else ('peak' if h in [7,8,9,16,17,18] else 'off_peak')
    df['time_cat'] = df['hour'].apply(get_time_cat)

    total_points = len(df)
    if total_points == 0: return None
    
    gyro_mag = np.sqrt(df['gyro_x']**2 + df['gyro_y']**2 + df['gyro_z']**2)

    features = {
        'avg_speed': df['gps_speed_kmh'].mean(),
        'max_speed': df['gps_speed_kmh'].max(),
        'std_speed_var': df['gps_speed_kmh'].std(),
        'weekend_ratio': df['is_weekend'].sum() / total_points,
        'night_ride_ratio': (df['time_cat'] == 'night').sum() / total_points,
        'peak_hour_ratio': (df['time_cat'] == 'peak').sum() / total_points,
        'vibration_index': df['acc_z'].std(),
        'stop_ratio': (df['gps_speed_kmh'] < 3).sum() / total_points,
        'rain_ride_ratio': df['weather_rain'].sum() / total_points,
        'cold_ride_ratio': (df['weather_temp_c'] < 15).sum() / total_points,
        'cornering_intensity': gyro_mag.mean(),
        'total_dist_km': df['gps_speed_kmh'].sum() / 3600.0 # NEW
    }
    
    return pd.DataFrame([features]).fillna(0)

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "active", "model_loaded": engine is not None})

@app.route('/predict', methods=['POST'])
def predict():
    """
    Input: Raw JSON Trip Data.
    Output: JSON User Profile.
    """
    if not engine: return jsonify({"error": "Model not loaded"}), 503

    data = request.json
    user_id = data.get('userId', 'unknown')
    trips = data.get('trips', [])
    
    if not trips: return jsonify({"error": "No trip data provided"}), 400
    
    feature_vector = calculate_features_from_waypoints(trips)
    if feature_vector is None: return jsonify({"error": "Insufficient data"}), 400

    cols = [
        'avg_speed', 'max_speed', 'std_speed_var', 
        'weekend_ratio', 'night_ride_ratio', 'peak_hour_ratio', 
        'vibration_index', 'stop_ratio',
        'rain_ride_ratio', 'cold_ride_ratio',
        'cornering_intensity'
    ]
    
    # 1. Scale Features
    X_scaled = engine.scaler.transform(feature_vector[cols])
    
    # 1.5 Apply Manual Weights (Consistency with Training)
    X_scaled = ClusterEngine.apply_feature_weights(X_scaled)
    
    # =========================================================


    # 2. Predict with Temperature Scaling (Softening)
    # Standard .predict_proba() is too confident (1.0 vs 0.0).
    # We access log-probs and divide by Temperature > 1.0 to smooth the distribution.
    log_probs = engine.model._estimate_weighted_log_prob(X_scaled)[0]
    
    # Temperature: Higher = Softer/Fuzzier. Lower = Sharper.
    T = 50.0 
    
    # Softmax with temp (Numerically Stable)
    logits = log_probs / T
    logits_shifted = logits - np.max(logits) # Prevent underflow
    exp_logits = np.exp(logits_shifted)
    probs = exp_logits / np.sum(exp_logits)
    
    # 3. Format Output
    dist = []
    for i, p in enumerate(probs):
        name = engine.cluster_names.get(i, f"Unknown_{i}")
        dist.append({"personaId": name, "probability": round(float(p), 4)})
    
    dist.sort(key=lambda x: x['probability'], reverse=True)
    
    response = {
        "userId": user_id,
        "profileVersion": PROFILE_VERSION,
        "profileLastUpdated": datetime.utcnow().isoformat() + "Z",
        "dataPointsUsed": len(trips),
        "primaryProfile": dist[0]['personaId'],
        "primaryProfileConfidence": dist[0]['probability'],
        "profileDistribution": dist,
        "keyMetrics": {
            "avgSpeed_kmh": round(feature_vector['avg_speed'].iloc[0], 1),
            "rainTolerance": round(feature_vector['rain_ride_ratio'].iloc[0], 2),
            "corneringIntensity": round(feature_vector['cornering_intensity'].iloc[0], 2),
            "totalDistance_km": round(feature_vector['total_dist_km'].iloc[0], 2),
            "weekdayRideRatio": round(feature_vector['weekend_ratio'].iloc[0], 2),
            "routeDiversityIndex": round(feature_vector['std_speed_var'].iloc[0], 2), # Maps to Speed Variance
            "totalRides": len(trips) # FR-07
        },
        # Full Feature Vector for Retraining (FR-11)
        "trainingFeatures": {k: round(v, 5) for k, v in feature_vector[[
            'avg_speed', 'max_speed', 'std_speed_var', 
            'weekend_ratio', 'night_ride_ratio', 'peak_hour_ratio', 
            'vibration_index', 'stop_ratio',
            'rain_ride_ratio', 'cold_ride_ratio',
            'cornering_intensity'
        ]].iloc[0].to_dict().items()}
    }
    
    # Persistence (FR-05 + User Summary)
    db = load_trip_db()
    db.append(response)
    save_trip_db(db)
    
    return jsonify(response)

@app.route('/stats', methods=['GET'])
def stats():
    """
    Returns raw data for the Parallel Coordinates plot.
    """
    if not engine: return jsonify({"error": "Model not loaded"}), 503
    
    try:
        # Load real user data for the visualization
        df = pd.read_csv(DATA_FILE)
        
        # Take a random sample to keep the dashboard responsive
        sample_size = min(len(df), 200)
        sample = df.sample(n=sample_size).to_dict(orient='records')
        
        counts = df['primary_profile'].value_counts().to_dict()
        
        return jsonify({
            "clusters": [], 
            "userCounts": counts,
            "rawData": sample 
        })
        
    except Exception as e:
        print(f"Stats Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/users', methods=['GET'])
def get_users():
    """Returns list of unique User IDs in the DB."""
    db = load_trip_db()
    users = list(set([entry['userId'] for entry in db]))
    users.sort()
    return jsonify(users)

@app.route('/user_summary/<user_id>', methods=['GET'])
def get_user_summary(user_id):
    """Aggregates all trips for a specific user."""
    db = load_trip_db()
    user_trips = [t for t in db if t['userId'] == user_id]
    
    if not user_trips:
        return jsonify({"error": "User not found"}), 404
        
    total_trips = len(user_trips)
    
    # Aggregate Persona Probabilities (Soft Voting)
    persona_accumulation = {}
    
    for t in user_trips:
        # Check if we have the detail distribution
        if 'profileDistribution' in t and t['profileDistribution']:
            for entry in t['profileDistribution']:
                pid = entry['personaId']
                prob = entry['probability']
                persona_accumulation[pid] = persona_accumulation.get(pid, 0.0) + prob
        else:
            # Fallback: Hard vote if legacy data
            pid = t['primaryProfile']
            persona_accumulation[pid] = persona_accumulation.get(pid, 0.0) + 1.0
            
    # Calculate Dist
    dist = []
    for pid, total_score in persona_accumulation.items():
        if total_score > 0:
            prob = total_score / total_trips
            dist.append({
                "personaId": pid, 
                "probability": round(prob, 4),
                "count": round(total_score, 4), # Frontend compat
                "percentage": round(prob * 100, 1) # Frontend compat
            })
    
    dist.sort(key=lambda x: x['probability'], reverse=True)

    # Aggregate Key Metrics (FR-07)
    total_dist = 0.0
    total_speed = 0.0
    total_weekday = 0.0
    total_diversity = 0.0
    
    for t in user_trips:
        m = t.get('keyMetrics', {})
        total_dist += m.get('totalDistance_km', 0)
        total_speed += m.get('avgSpeed_kmh', 0)
        total_weekday += m.get('weekdayRideRatio', 0)
        total_diversity += m.get('routeDiversityIndex', m.get('std_speed_var', 0)) # Fallback

    json_profile = {
        "userId": user_id,
        "profileVersion": PROFILE_VERSION,
        "profileLastUpdated": datetime.utcnow().isoformat() + "Z",
        "dataPointsUsed": total_trips,
        "primaryProfile": dist[0]['personaId'] if dist else "Unknown",
        "primaryProfileConfidence": dist[0]['probability'] if dist else 0.0,
        "profileDistribution": dist,
        "keyMetrics": {
            "totalRides": total_trips,
            "totalDistance_km": round(total_dist, 2),
            "avgSpeed_kmh": round(total_speed / total_trips, 1) if total_trips else 0,
            "weekdayRideRatio": round(total_weekday / total_trips, 2) if total_trips else 0,
            "routeDiversityIndex": round(total_diversity / total_trips, 2) if total_trips else 0
        }
    }
    
    return jsonify(json_profile)

@app.route('/users/<user_id>', methods=['DELETE'])
def delete_user(user_id):
    """
    GDPR Right to Erasure.
    Permanently deletes all data associated with the given user_id.
    """
    db = load_trip_db()
    
    # Filter out the user's data
    initial_count = len(db)
    new_db = [entry for entry in db if entry['userId'] != user_id]
    
    if len(new_db) == initial_count:
        return jsonify({"error": "User not found"}), 404
        
    save_trip_db(new_db)
    print(f"Server: Deleted {initial_count - len(new_db)} entries for user {user_id}")
    
    return jsonify({"status": "success", "message": f"User {user_id} and all associated data have been permanently deleted."})

@app.route('/retrain', methods=['POST'])
def retrain():
    def run_pipeline():
        print("Server: Starting background retraining (Incremental)...")
        result = subprocess.run([sys.executable, "main.py", "--skip-generation"], capture_output=True, text=True)
        if result.returncode == 0:
            print("Server: Retraining complete. Reloading model...")
            load_model()
        else:
            print(f"Server: Retraining FAILED.\n{result.stderr}")
            print(f"Output: {result.stdout}")

    thread = threading.Thread(target=run_pipeline)
    thread.start()
    
    return jsonify({"status": "accepted", "message": "Incremental retraining started (Simulated Data only)."}), 202

if __name__ == "__main__":
    load_model()
    app.run(host='0.0.0.0', port=5001, debug=True)