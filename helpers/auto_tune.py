import pandas as pd
import numpy as np
from cluster_engine import ClusterEngine
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# 1. Load the messy/realistic data
print("Loading data...")
try:
    df = pd.read_csv("../data/user_features.csv")
except:
    print("Error: Run 'python main.py' first to generate data features.")
    exit()

# 2. Define the Grid to Search
param_grid = {
    "reg_covar": [0.001, 0.01, 0.05, 0.1, 0.25],  # Sharp vs Blurry boundaries
    "time_weight": [0.1, 0.2, 0.35, 0.5, 1.0],    # How much Calendar matters
    "var_weight": [1.0, 1.5, 2.0, 3.0]            # How much Smoothness matters
}

best_score = -1
best_params = {}
best_distribution = {}

print(f"\n--- STARTING AUTO-TUNER ({len(df)} users) ---")
print(f"{'Reg':<8} | {'Time':<6} | {'Var':<6} | {'Acc %':<8} | {'MinCluster':<10} |Status")
print("-" * 65)

for reg in param_grid["reg_covar"]:
    for time_w in param_grid["time_weight"]:
        for var_w in param_grid["var_weight"]:
            
            # Train a temporary model
            engine = ClusterEngine(n_components=10, reg_covar=reg)
            try:
                X_scaled, _ = engine.train(df, time_weight=time_w, var_weight=var_w)
                labels = engine.model.predict(X_scaled)
                
                # Calculate Accuracy (Did we guess the label correctly?)
                accuracy = engine.map_clusters_to_personas(df, labels)
                
                # Check Distribution Health (Did any cluster die?)
                unique, counts = np.unique(labels, return_counts=True)
                min_cluster_size = counts.min() if len(counts) == 10 else 0
                
                # SCORING LOGIC
                # We want High Accuracy AND No dead clusters (<50 users)
                is_valid = min_cluster_size > 50
                
                status = "OK" if is_valid else "COLLAPSED"
                if is_valid and accuracy > best_score:
                    best_score = accuracy
                    best_params = {"reg": reg, "time": time_w, "var": var_w}
                    best_distribution = dict(zip(unique, counts))
                    status = "**NEW BEST**"
                
                print(f"{reg:<8} | {time_w:<6} | {var_w:<6} | {accuracy:.1%}   | {min_cluster_size:<10} | {status}")
                
            except Exception as e:
                print(f"Error with params {reg}, {time_w}, {var_w}: {e}")

print("\n" + "="*30)
print("🏆 WINNING CONFIGURATION 🏆")
print("="*30)
print(f"Regularization (reg_covar): {best_params.get('reg')}")
print(f"Time Weight (time_weight):  {best_params.get('time')}")
print(f"Variance Weight (var_weight): {best_params.get('var')}")
print(f"Final Accuracy: {best_score:.2%}")
print("-" * 30)