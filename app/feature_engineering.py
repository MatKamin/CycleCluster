import pandas as pd
import numpy as np
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Configuration
INPUT_FILE = "../data/labeled_test_data.csv"
OUTPUT_FILE = "../data/user_features.csv"

def preprocess_data(df):
    """
    Cleans raw sensor data
    """
    initial_count = len(df)
    
    # Check for new Gyro columns (FR-10)
    required_cols = ['gps_speed_kmh', 'timestamp', 'user_id', 'weather_rain', 'weather_temp_c', 'gyro_x', 'gyro_y', 'gyro_z', 'acc_x', 'acc_y', 'acc_z']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Input file is missing columns: {missing}. Run the new generator first!")

    df = df.dropna(subset=required_cols)
    df = df[df['gps_speed_kmh'] < 100]
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Time helpers
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'] >= 5
    
    print(f"Preprocessing complete. Rows: {initial_count} -> {len(df)}")
    return df

def get_time_category(hour):
    if 6 <= hour < 10 or 16 <= hour < 19:
        return 'peak'
    elif 22 <= hour or hour < 5:
        return 'night'
    else:
        return 'off_peak'

def extract_features(df):
    """
    Aggregates raw rows into a single behavioral vector per user.
    """
    user_groups = df.groupby('user_id')
    features_list = []
    
    for user_id, group in user_groups:
        total_points = len(group)
        
        # 1. Standard Metrics
        avg_speed = group['gps_speed_kmh'].mean()
        max_speed = group['gps_speed_kmh'].max()
        std_speed = group['gps_speed_kmh'].std()
        weekend_ratio = group['is_weekend'].sum() / total_points
        
        # 2. Time Preferences
        group['time_cat'] = group['hour'].apply(get_time_category)
        night_ratio = (group['time_cat'] == 'night').sum() / total_points
        peak_ratio = (group['time_cat'] == 'peak').sum() / total_points
        
        # 3. Vibration, Stops, & Gyro
        vibration_index = group['acc_z'].std()
        stop_ratio = (group['gps_speed_kmh'] < 3).sum() / total_points
        
        # Gyroscope Feature
        gyro_mag = np.sqrt(group['gyro_x']**2 + group['gyro_y']**2 + group['gyro_z']**2)
        cornering_intensity = gyro_mag.mean()
        
        # 4. Weather Metrics
        rain_ride_ratio = group['weather_rain'].sum() / total_points
        cold_ride_ratio = (group['weather_temp_c'] < 15).sum() / total_points

        # 5. Metadata
        # Approx distance assuming 1Hz sampling: sum(km/h) / 3600
        total_dist_km = group['gps_speed_kmh'].sum() / 3600.0

        features_list.append({
            'user_id': user_id,
            'avg_speed': avg_speed,
            'max_speed': max_speed,
            'std_speed_var': std_speed,
            'weekend_ratio': weekend_ratio,
            'night_ride_ratio': night_ratio,
            'peak_hour_ratio': peak_ratio,
            'vibration_index': vibration_index,
            'stop_ratio': stop_ratio,
            'rain_ride_ratio': rain_ride_ratio, 
            'cold_ride_ratio': cold_ride_ratio,
            'cornering_intensity': cornering_intensity,
            'total_dist_km': total_dist_km, # NEW
            'true_label': group['persona_label'].iloc[0]
        })
        
    return pd.DataFrame(features_list)

if __name__ == "__main__":
    print("Loading data...")
    raw_df = pd.read_csv(INPUT_FILE)
    
    print("Preprocessing...")
    clean_df = preprocess_data(raw_df)
    
    print("Extracting features...")
    user_features = extract_features(clean_df)
    
    user_features.to_csv(OUTPUT_FILE, index=False)
    print(f"Feature engineering complete. Saved {len(user_features)} user profiles to '{OUTPUT_FILE}'.")
    print(user_features[['user_id', 'cornering_intensity', 'true_label']].head())