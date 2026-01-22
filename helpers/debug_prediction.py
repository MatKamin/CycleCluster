import joblib
import numpy as np
from sklearn.mixture import GaussianMixture
from cluster_engine import ClusterEngine

MODEL_FILE = "../models/gmm_model.pkl"

def test_prediction_logic():
    print(f"Loading {MODEL_FILE}...")
    try:
        engine = joblib.load(MODEL_FILE)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    # Create dummy 11-dimensional feature vector (matching server.py)
    # Features: [avg_speed, max_speed, std_speed_var, weekend_ratio, night_ride_ratio,
    #            peak_hour_ratio, vibration_index, stop_ratio, rain_ride_ratio, cold_ride_ratio, cornering_intensity]
    dummy_features = np.zeros((1, 11))
    
    print("Scaling features...")
    try:
        X_scaled = engine.scaler.transform(dummy_features)
    except Exception as e:
        print(f"Scaling failed: {e}")
        return

    print("Attempting prediction using _estimate_weighted_log_prob...")
    try:
        # This is the line I added to server.py
        log_probs = engine.model._estimate_weighted_log_prob(X_scaled)[0]
        print(f"Log Probs obtained: {log_probs}")
        
        # Stable Softmax
        T = 500.0
        logits = log_probs / T
        logits_shifted = logits - np.max(logits)
        exp_logits = np.exp(logits_shifted)
        probs = exp_logits / np.sum(exp_logits)
        print(f"Probs: {probs}")
        print("Success!")
        
    except AttributeError as e:
        print(f"CRASH: AttributeError: {e}")
        print("The method _estimate_weighted_log_prob might not exist on this object.")
        print(f"Type of engine.model: {type(engine.model)}")
    except Exception as e:
        print(f"CRASH: {e}")

if __name__ == "__main__":
    test_prediction_logic()
