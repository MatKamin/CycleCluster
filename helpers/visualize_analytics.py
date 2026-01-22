import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import MinMaxScaler
import os

# Configuration
INPUT_FILE = "../data/clustered_users.csv"
GRAPHICS_DIR = "graphics"

# Ensure output directory exists
os.makedirs(GRAPHICS_DIR, exist_ok=True)

def load_data():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found. Run main.py first.")
        return None
    return pd.read_csv(INPUT_FILE)

def plot_confusion_matrix(df):
    """
    Generates a Confusion Matrix comparing (True Label) vs (Predicted Primary Profile).
    """
    print("Generating Confusion Matrix...")
    
    y_true = df['true_label']
    y_pred = df['primary_profile']
    
    labels = sorted(list(set(y_true.unique()) | set(y_pred.unique())))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    # Normalize
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, ax = plt.subplots(figsize=(14, 12))
    cax = ax.matshow(cm_norm, cmap='Blues')
    fig.colorbar(cax)
    
    # Axis formatting
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="left")
    ax.set_yticklabels(labels)
    
    # Annotate cells
    threshold = cm_norm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            # Show Raw count and (Percentage)
            text = f"{val}\n({cm_norm[i, j]:.0%})"
            color = "white" if cm_norm[i, j] > threshold else "black"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9)
            
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix: GMM Clustering Performance', pad=20)
    plt.tight_layout()
    plt.savefig(f"{GRAPHICS_DIR}/confusion_matrix.png", dpi=150)
    plt.close()

def plot_radar_charts(df):
    """
    Generates a Radar Chart comparing the centroids of each Persona.
    Values are normalized 0-1 for fair comparison.
    """
    print("Generating Radar Charts...")
    
    features = [
        'avg_speed', 'max_speed', 'std_speed_var', 
        'weekend_ratio', 'night_ride_ratio', 'peak_hour_ratio',
        'vibration_index', 'stop_ratio', 'cornering_intensity'
    ]
    
    # Normalize features 0-1 so they fit on the radar
    scaler = MinMaxScaler()
    df_norm = df.copy()
    df_norm[features] = scaler.fit_transform(df[features])
    
    # Group by Persona
    centroids = df_norm.groupby('primary_profile')[features].mean()
    
    # Setup Radar
    labels = features
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1] # Close the loop
    
    # Create a subplot for each persona (grid layout)
    personas = centroids.index.tolist()
    # 2 columns, ceil(N/2) rows
    rows = (len(personas) + 1) // 2
    
    fig, axes = plt.subplots(rows, 2, subplot_kw=dict(polar=True), figsize=(12, rows * 5))
    axes = axes.flatten()
    
    for i, persona in enumerate(personas):
        ax = axes[i]
        
        values = centroids.loc[persona].tolist()
        values += values[:1] # Close loop
        
        ax.plot(angles, values, linewidth=2, linestyle='solid', label=persona)
        ax.fill(angles, values, alpha=0.25)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, size=8)
        ax.set_title(persona, size=11, weight='bold', position=(0.5, 1.1))
        
        # Fixed y-limits for consistency
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8])
        ax.set_yticklabels([]) # Hide radial labels for cleanliness
    
    # Hide unused subplots
    for j in range(i+1, len(axes)):
        axes[j].axis('off')
        
    plt.suptitle("Persona Fingerprints (Normalized Feature Profiles)", fontsize=16, y=1.0)
    plt.tight_layout()
    plt.savefig(f"{GRAPHICS_DIR}/radar_profiles.png", dpi=150)
    plt.close()

def plot_box_distributions(df):
    """
    Generates Box Plots for critical discriminating features.
    """
    print("Generating Box Plots...")
    
    # We select 4 key features to visualize
    key_features = [
        ('avg_speed', 'Average Speed (km/h)'),
        ('vibration_index', 'Vibration (Surface Roughness)'),
        ('cornering_intensity', 'Gyro Intensity (Cornering)'),
        ('weekend_ratio', 'Weekend Ride Ratio')
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    personas = sorted(df['primary_profile'].unique())
    
    # Generate colors
    colors = plt.cm.tab10(np.linspace(0, 1, len(personas)))
    res = {p: c for p, c in zip(personas, colors)}

    for i, (col, title) in enumerate(key_features):
        ax = axes[i]
        
        # Prepare data list for boxplot
        data_to_plot = [df[df['primary_profile'] == p][col].values for p in personas]
        
        bp = ax.boxplot(data_to_plot, patch_artist=True, vert=False, labels=personas)
        
        # Colorize
        for patch, persona in zip(bp['boxes'], personas):
            patch.set_facecolor(res[persona])
            patch.set_alpha(0.6)
            
        ax.set_title(title, fontsize=12, weight='bold')
        ax.grid(True, linestyle=':', alpha=0.6)
        
    plt.suptitle("Feature Distributions by Persona", fontsize=16)
    plt.tight_layout()
    plt.savefig(f"{GRAPHICS_DIR}/feature_distributions.png", dpi=150)
    plt.close()

if __name__ == "__main__":
    df = load_data()
    if df is not None:
        plot_confusion_matrix(df)
        plot_radar_charts(df)
        plot_box_distributions(df)
        print(f"\n✅ All graphics generated in '{GRAPHICS_DIR}/'")
