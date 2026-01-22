import pandas as pd
import numpy as np
import uuid
from datetime import datetime, timedelta
import random
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ==========================================
# CONFIGURATION
# ==========================================
NUM_USERS = 1000 
MIN_TRIPS = 50
MAX_TRIPS = 100
OUTPUT_FILE = "../data/labeled_test_data.csv"

TRIP_MIN_SECONDS = 300
TRIP_MAX_SECONDS = 900

# ==========================================
# PERSONA DEFINITIONS (Gaussian Centers)
# ==========================================
# Instead of fixed values, these are the "Mean" (Center) of the Bell Curve.
# The generator will apply a Standard Deviation (Spread) to every trip.
PERSONAS = {
    "P_01_Commuter": { 
        "speed_avg": 19, "speed_std": 5.0, 
        "stops_avg": 0.10,
        "vib_avg": 1.0, 
        "gyro_scale": 1.0 
    },
    "P_02_Sport_Road": { 
        "speed_avg": 32, "speed_std": 6.0, 
        "stops_avg": 0.02, 
        "vib_avg": 0.9, 
        "gyro_scale": 1.5 # Leans more
    },
    "P_03_Occasional": { 
        "speed_avg": 15, "speed_std": 5.5, 
        "stops_avg": 0.15, 
        "vib_avg": 1.0, 
        "gyro_scale": 0.8 
    },
    "P_04_MTB": { 
        "speed_avg": 14, "speed_std": 8.0, 
        "stops_avg": 0.05, 
        "vib_avg": 2.5, # High vibration center
        "gyro_scale": 2.0 
    },
    "P_05_E-Bike": { 
        "speed_avg": 24, "speed_std": 4.0,
        "stops_avg": 0.05, 
        "vib_avg": 0.9, 
        "gyro_scale": 0.9 
    },
    "P_06_Urban_LastMile": { 
        "speed_avg": 13, "speed_std": 5.0, 
        "stops_avg": 0.45, # High stops center
        "vib_avg": 1.1, 
        "gyro_scale": 1.2 
    },
    "P_07_Safety": { 
        "speed_avg": 9, "speed_std": 4.0, 
        "stops_avg": 0.10, 
        "vib_avg": 0.9, 
        "gyro_scale": 0.5 
    },
    "P_08_Fair_Weather": { 
        "speed_avg": 20, "speed_std": 5.0, 
        "stops_avg": 0.05, 
        "vib_avg": 1.0, 
        "gyro_scale": 1.0 
    },
    "P_09_Night_Rider": { 
        "speed_avg": 22, "speed_std": 5.0, 
        "stops_avg": 0.05, 
        "vib_avg": 1.0, 
        "gyro_scale": 1.0 
    },
    "P_10_Strava_Hunter": { 
        "speed_avg": 34, "speed_std": 10.0, 
        "stops_avg": 0.02, 
        "vib_avg": 1.0, 
        "gyro_scale": 2.5 
    },
}

def get_weather(timestamp):
    is_rain = random.random() < 0.30
    base_temp = random.randint(5, 20)
    if is_rain: base_temp -= 3
    return {"temp_c": base_temp, "is_rain": is_rain}

def generate_complex_data():
    print(f"Generating Gaussian Noise dataset for {NUM_USERS} users...")
    
    if os.path.exists(OUTPUT_FILE): os.remove(OUTPUT_FILE)
        
    dummy_df = pd.DataFrame(columns=[
        "user_id", "timestamp", "persona_label", "gps_lat", "gps_lon", 
        "gps_speed_kmh", "gps_alt", "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z", 
        "weather_temp_c", "weather_rain"
    ])
    dummy_df.to_csv(OUTPUT_FILE, index=False)

    data_rows = []
    persona_keys = list(PERSONAS.keys())
    total_rows = 0
    
    for i in range(NUM_USERS):
        primary_persona_name = persona_keys[i % len(persona_keys)]
        traits = PERSONAS[primary_persona_name]
        user_id = str(uuid.uuid4())
        num_trips = random.randint(MIN_TRIPS, MAX_TRIPS)
        
        for _ in range(num_trips):
            # --- DATE & TIME NOISE ---
            # Even a Commuter doesn't ride at exactly 8:00 AM every day.
            base_date = datetime(2025, 10, 6)
            
            # 20% Chance to ride on "Wrong" days (Weekend commuter, etc.)
            is_rebel = random.random() < 0.20
            
            # Determine Day
            if "Commuter" in primary_persona_name or "Urban" in primary_persona_name:
                day_type = "weekend" if is_rebel else "weekday"
            elif "Sport" in primary_persona_name or "Fair" in primary_persona_name:
                day_type = "weekday" if is_rebel else "weekend"
            else:
                day_type = random.choice(["weekday", "weekend"])
                
            if day_type == "weekday": day_offset = random.choice([0, 1, 2, 3, 4])
            else: day_offset = random.choice([5, 6])
            day_offset += (random.randint(0, 3) * 7)
            
            # Determine Hour
            if "Night" in primary_persona_name:
                hour = int(np.clip(np.random.normal(23, 2), 0, 23)) # Bell curve around 11 PM
            elif "Commuter" in primary_persona_name and not is_rebel:
                # Bimodal distribution (Morning or Evening Peak)
                if random.random() < 0.5: hour = int(np.clip(np.random.normal(8, 1), 6, 11))
                else: hour = int(np.clip(np.random.normal(17, 1), 15, 20))
            else:
                # Night Ride Probabilities
                night_prob = 0.05 # Base chance for others
                
                if "E-Bike" in primary_persona_name:
                    night_prob = 0.20 # Increased for E-Bike
                elif "Fair" in primary_persona_name:
                    night_prob = 0.01 # Almost zero for Fair Weather

                if random.random() < night_prob:
                     hour = int(np.clip(np.random.normal(23, 1), 0, 23))
                else:
                     hour = int(np.clip(np.random.normal(14, 4), 6, 22)) # Broad day spread

            start_time = base_date + timedelta(days=day_offset)
            start_time = start_time.replace(hour=hour % 24, minute=random.randint(0, 59))
            weather = get_weather(start_time)

            # ==========================================
            # USER-LEVEL BIAS (The Personality)
            # ==========================================
            # Some Commuters are fast (22kmh), some are slow (15kmh).
            speed_bias = np.random.normal(1.0, 0.25) # +/- 25% User Variance

            # ==========================================
            # TRIP-LEVEL GAUSSIAN NOISE
            # ==========================================
            
            # 1. STOP PROBABILITY (Gaussian Center + Spread)
            # Urban (0.45) might have a trip with 0.25 (Good traffic) or 0.65 (Bad traffic)
            # Spread = 0.15 standard deviation
            trip_stop_prob = np.random.normal(traits["stops_avg"], 0.15)
            trip_stop_prob = np.clip(trip_stop_prob, 0.0, 0.9) # Clamp values
            
            # 2. VIBRATION BASE (Gaussian Center + Spread)
            # MTB (2.5) might hit a smooth patch (1.5). Road (0.9) might hit cobbles (1.3).
            trip_vib_base = np.random.normal(traits["vib_avg"], 0.3)
            trip_vib_base = np.clip(trip_vib_base, 0.1, 4.0)

            # 3. GYRO AGGRESSION (Gaussian Center + Spread)
            trip_gyro_scale = np.random.normal(traits["gyro_scale"], 0.4)
            trip_gyro_scale = np.clip(trip_gyro_scale, 0.1, 4.0)
            
            # 4. SPEED MOOD (Gaussian Center + Spread)
            # Mood affects the MEAN speed for this specific trip
            trip_speed_mood = np.random.normal(1.0, 0.15) # +/- 15% swing

            trip_duration = random.randint(TRIP_MIN_SECONDS, TRIP_MAX_SECONDS)
            
            for sec in range(0, trip_duration, 5): 
                current_time = start_time + timedelta(seconds=sec)
                
                # STOP LOGIC (Using the trip-specific probability)
                if random.random() < trip_stop_prob:
                    speed = 0.0
                else:
                    # SPEED LOGIC
                    # Base = Persona Avg * User Bias (Personality) * Trip Mood (Day-to-day var)
                    base_avg = traits["speed_avg"] * speed_bias * trip_speed_mood
                    # Individual waypoint noise
                    speed = np.random.normal(base_avg, traits["speed_std"])
                    speed = max(0, speed)
                
                # VIB LOGIC
                # X/Y are lateral/longitudinal, Z is vertical (Gravity + Bump)
                acc_x = np.random.normal(0.0, trip_vib_base * 0.05)
                acc_y = np.random.normal(0.0, trip_vib_base * 0.05)
                acc_z = np.random.normal(1.0, trip_vib_base * 0.1) # Noise scales with intensity
                
                # GYRO LOGIC
                # Base wobble (0.1) scaled by the trip's cornering aggression
                gyro_std = 0.1 * trip_gyro_scale
                gyro_x = np.random.normal(0, gyro_std)
                gyro_y = np.random.normal(0, gyro_std)
                gyro_z = np.random.normal(0, gyro_std)

                data_rows.append({
                    "user_id": user_id,
                    "timestamp": current_time,
                    "persona_label": primary_persona_name, 
                    "gps_lat": 48.20, "gps_lon": 16.37,
                    "gps_speed_kmh": round(speed, 1),
                    "gps_alt": 200,
                    "acc_x": round(acc_x, 2), # NEW
                    "acc_y": round(acc_y, 2), # NEW
                    "acc_z": round(acc_z, 2),
                    "gyro_x": round(gyro_x, 2),
                    "gyro_y": round(gyro_y, 2),
                    "gyro_z": round(gyro_z, 2),
                    "weather_temp_c": weather['temp_c'],
                    "weather_rain": 1 if weather['is_rain'] else 0
                })

        # Batch Write
        if len(data_rows) > 50000 or (i + 1) == NUM_USERS:
            df_chunk = pd.DataFrame(data_rows)
            df_chunk.to_csv(OUTPUT_FILE, mode='a', header=False, index=False)
            total_rows += len(data_rows)
            data_rows = [] 
            print(f"Processed {i+1}/{NUM_USERS} users... (Total Rows: {total_rows:,})")

    print(f"Done! Saved {total_rows:,} rows with Gaussian Persona Noise.")

if __name__ == "__main__":
    generate_complex_data()