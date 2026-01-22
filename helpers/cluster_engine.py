import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import joblib
from scipy.optimize import linear_sum_assignment

# Configuration
INPUT_FILE = "../data/user_features.csv"
OUTPUT_FILE = "../data/clustered_users.csv"
MODEL_FILE = "gmm_model.pkl"
PLOT_FILE = "cluster_visualization.png"

class ClusterEngine:
    # 1. Accept reg_covar here so Auto-Tuner can change it
    def __init__(self, n_components=10, reg_covar=0.1):
        self.n_components = n_components
        self.reg_covar = reg_covar
        self.model = GaussianMixture(
            n_components=n_components, 
            random_state=42, 
            max_iter=500,           
            n_init=5,               
            covariance_type='full',
            reg_covar=reg_covar  # Use the passed value
        )
        self.scaler = StandardScaler()
        self.cluster_names = {} 

    # 2. Accept weights here so Auto-Tuner can change them
    def train(self, df, time_weight=0.2, var_weight=1.5):
        feature_cols = [
            'avg_speed', 'max_speed', 'std_speed_var', 
            'weekend_ratio', 'night_ride_ratio', 'peak_hour_ratio', 
            'vibration_index', 'stop_ratio',
            'rain_ride_ratio', 'cold_ride_ratio',
            'cornering_intensity' 
        ]
        
        missing = [col for col in feature_cols if col not in df.columns]
        if missing: raise ValueError(f"Missing columns: {missing}")

        X = df[feature_cols].copy()
        X_scaled = self.scaler.fit_transform(X)
        
        # --- DYNAMIC WEIGHTING ---
        # Variance (Index 2)
        X_scaled[:, 2] *= var_weight  
        
        # Time/Date (Indices 3,4,5)
        X_scaled[:, 3] *= time_weight
        X_scaled[:, 4] *= time_weight
        X_scaled[:, 5] *= time_weight
        
        print(f"Training GMM (reg={self.reg_covar}, time={time_weight}, var={var_weight})...")
        self.model.fit(X_scaled)
        
        return X_scaled, feature_cols

    def map_clusters_to_personas(self, df, cluster_labels):
        df['temp_cluster_id'] = cluster_labels
        all_personas = sorted(df['true_label'].unique())
        cost_matrix = np.zeros((self.n_components, len(all_personas)))
        
        for cluster_i in range(self.n_components):
            cluster_group = df[df['temp_cluster_id'] == cluster_i]
            for persona_j, persona_name in enumerate(all_personas):
                count = (cluster_group['true_label'] == persona_name).sum()
                cost_matrix[cluster_i, persona_j] = -count

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        self.cluster_names = {}
        correct_matches = 0
        total_samples = len(df)
        
        for r, c in zip(row_ind, col_ind):
            assigned_persona = all_personas[c]
            match_count = -int(cost_matrix[r, c])
            self.cluster_names[r] = assigned_persona
            correct_matches += match_count
            
        return correct_matches / total_samples

    def predict_soft(self, X_scaled):
        return self.model.predict_proba(X_scaled)

    def visualize_clusters(self, df, labels):
        # (Visualization code kept simple for brevity)
        pass

if __name__ == "__main__":
    # Default behavior if run directly
    df = pd.read_csv(INPUT_FILE)
    engine = ClusterEngine(n_components=10, reg_covar=0.01)
    X_scaled, feature_cols = engine.train(df)
    labels = engine.model.predict(X_scaled)
    acc = engine.map_clusters_to_personas(df, labels)
    print(f"Accuracy: {acc:.2%}")
    joblib.dump(engine, MODEL_FILE)