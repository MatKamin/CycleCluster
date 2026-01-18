import os
import threading # Force Reload 2
import subprocess
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS

# --- IMPORT CLASS DEFINITION ---
# Essential for unpickling the model, but we won't use its internal logic for weighting
from cluster_engine_actual import ClusterEngine 

# --- CONFIGURATION ---
MODEL_FILE = "gmm_model.pkl"
DATA_FILE = "clustered_users.csv"
PROFILE_VERSION = "1.1.0"

app = Flask(__name__)
CORS(app) 

engine = None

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
            # Enrich with Mock Weather
            is_rain = 1 if np.random.random() < 0.3 else 0
            temp = np.random.randint(10, 25)
            if is_rain: temp -= 5
            
            all_rows.append({
                'timestamp': point['timestamp'],
                'gps_speed_kmh': point.get('gpsSpeedKmh', 0),
                'acc_z': point.get('accelerometerZ', 1.0),
                'gyro_x': point.get('gyroX', 0),
                'gyro_y': point.get('gyroY', 0),
                'gyro_z': point.get('gyroZ', 0),
                'weather_rain': is_rain,
                'weather_temp_c': temp
            })
            
    df = pd.DataFrame(all_rows)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'] >= 5
    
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
        'cornering_intensity': gyro_mag.mean()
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
            "corneringIntensity": round(feature_vector['cornering_intensity'].iloc[0], 2)
        }
    }
    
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

@app.route('/retrain', methods=['POST'])
def retrain():
    def run_pipeline():
        print("Server: Starting background retraining...")
        result = subprocess.run(["python", "main.py"], capture_output=True, text=True)
        if result.returncode == 0:
            print("Server: Retraining complete. Reloading model...")
            load_model()
        else:
            print(f"Server: Retraining FAILED.\n{result.stderr}")

    thread = threading.Thread(target=run_pipeline)
    thread.start()
    
    return jsonify({"status": "accepted", "message": "Retraining started in background."}), 202

if __name__ == "__main__":
    load_model()
    app.run(host='0.0.0.0', port=5001, debug=True)