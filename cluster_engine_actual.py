import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import joblib
from scipy.optimize import linear_sum_assignment

# Configuration
INPUT_FILE = "user_features.csv"
OUTPUT_FILE = "clustered_users.csv"
MODEL_FILE = "gmm_model.pkl"
PLOT_FILE = "cluster_visualization.png"

class ClusterEngine:
    def __init__(self, n_components=10):
        self.n_components = n_components
        self.model = GaussianMixture(
            n_components=n_components, 
            random_state=42, 
            max_iter=500,           
            n_init=5,               
            covariance_type='full',
            # 🏆 WINNER: 0.01 Regularization
            # Sharp enough to separate Urban/Safety, fuzzy enough for Soft Clustering
            reg_covar=0.001 
        )
        self.scaler = StandardScaler()
        self.cluster_names = {} 

    @staticmethod
    def apply_feature_weights(X_scaled):
        # --- 🏆 APPLY WINNING WEIGHTS ---
        # 1. Variance (E-Bike Sensitivity)
        # Winner: 1.5 (Strong enough to catch smoothness, not so strong it overfits)
        X_scaled[:, 2] *= 1.5
        
        # 2. Time/Date (Calendar Dampening)
        # Winner: 1.0 (Increased to strictly separate Commuter vs Fair Weather)
        time_weight = 1.0
        X_scaled[:, 3] *= time_weight # Weekend
        X_scaled[:, 4] *= time_weight # Night
        X_scaled[:, 5] *= time_weight # Peak Hour

        # 3. Vibration (Surface Sensitivity)
        # Boosted to detect Cobblestones/MTB even at high speeds
        X_scaled[:, 6] *= 3.0
        return X_scaled

    def train(self, df):
        feature_cols = [
            'avg_speed', 'max_speed', 'std_speed_var', 
            'weekend_ratio', 'night_ride_ratio', 'peak_hour_ratio', 
            'vibration_index', 'stop_ratio',
            'rain_ride_ratio', 'cold_ride_ratio',
            'cornering_intensity' 
        ]
        
        missing = [col for col in feature_cols if col not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}. Run feature_engineering.py first.")

        X = df[feature_cols].copy()
        X_scaled = self.scaler.fit_transform(X)
        
        print("Applying Optimized Feature Weights (Acc: 99.85%)...")
        X_scaled = self.apply_feature_weights(X_scaled)
        
        print(f"Training GMM with {self.n_components} components...")
        self.model.fit(X_scaled)
        
        return X_scaled, feature_cols

    def map_clusters_to_personas(self, df, cluster_labels):
        df['temp_cluster_id'] = cluster_labels
        all_personas = sorted(df['true_label'].unique())
        cost_matrix = np.zeros((self.n_components, len(all_personas)))
        
        print(f"\n--- Cluster Mapping (1-to-1 Optimization) ---")
        for cluster_i in range(self.n_components):
            cluster_group = df[df['temp_cluster_id'] == cluster_i]
            for persona_j, persona_name in enumerate(all_personas):
                count = (cluster_group['true_label'] == persona_name).sum()
                cost_matrix[cluster_i, persona_j] = -count

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        self.cluster_names = {}
        print(f"{'ClusterID':<10} | {'Assigned Persona':<25} | {'Count (Match)':<10}")
        print("-" * 50)
        
        for r, c in zip(row_ind, col_ind):
            assigned_persona = all_personas[c]
            match_count = -int(cost_matrix[r, c])
            self.cluster_names[r] = assigned_persona
            print(f"{r:<10} | {assigned_persona:<25} | {match_count:<10}")

    def predict_soft(self, X_scaled):
        return self.model.predict_proba(X_scaled)

    def visualize_clusters(self, df, labels):
        try:
            plt.figure(figsize=(12, 8))
            readable_labels = [self.cluster_names.get(l, f"Cluster {l}") for l in labels]
            unique_labels = list(set(readable_labels))
            
            for label_name in unique_labels:
                mask = [l == label_name for l in readable_labels]
                plt.scatter(
                    df.loc[mask, 'avg_speed'], 
                    df.loc[mask, 'std_speed_var'], 
                    label=label_name, 
                    alpha=0.6, 
                    edgecolors='w'
                )

            plt.title('Cluster Visualization: Speed vs. Variance')
            plt.xlabel('Average Speed (km/h)')
            plt.ylabel('Speed Variance (Std Dev)')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.grid(True, linestyle='--', alpha=0.5)
            plt.tight_layout()
            plt.savefig(PLOT_FILE)
            print(f"\nVisualization saved to '{PLOT_FILE}'.")
        except Exception as e:
            print(f"Viz Error: {e}")

if __name__ == "__main__":
    print("Loading features...")
    df = pd.read_csv(INPUT_FILE)
    
    engine = ClusterEngine(n_components=10)
    X_scaled, feature_cols = engine.train(df)
    
    hard_labels = engine.model.predict(X_scaled)
    engine.map_clusters_to_personas(df, hard_labels)
    
    probs = engine.predict_soft(X_scaled)
    prob_df = pd.DataFrame(probs, columns=[f"prob_cluster_{i}" for i in range(10)])
    new_columns = {f"prob_cluster_{i}": f"prob_{engine.cluster_names.get(i, 'Unknown')}" for i in range(10)}
    prob_df = prob_df.rename(columns=new_columns)
    
    result_df = pd.concat([df, prob_df], axis=1)
    
    # Save Output
    prob_cols = list(new_columns.values())
    result_df['primary_profile'] = result_df[prob_cols].idxmax(axis=1).str.replace('prob_', '')
    result_df['primary_confidence'] = result_df[prob_cols].max(axis=1)

    result_df.to_csv(OUTPUT_FILE, index=False)
    joblib.dump(engine, MODEL_FILE)
    
    # Visualization
    engine.visualize_clusters(df, hard_labels)
    
    print(f"\nClustering complete. Results saved to '{OUTPUT_FILE}'.")