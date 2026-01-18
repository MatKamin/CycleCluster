import time
import os
import sys

def run_step(script_name):
    print(f"\n{'='*60}")
    print(f"Running Step: {script_name}...")
    print(f"{'='*60}")
    
    # Use the current Python interpreter executable
    result = os.system(f"{sys.executable} {script_name}") 
    
    if result != 0:
        print(f"ERROR: {script_name} failed execution.")
        sys.exit(1)

if __name__ == "__main__":
    total_start = time.time()
    
    # 1. GENERATE DATA (Creates labeled_test_data.csv with Weather columns)
    run_step("generate_data.py")
    
    # 2. FEATURE ENGINEERING (Calculates 'rain_ride_ratio')
    run_step("feature_engineering.py")
    
    # 3. CLUSTERING MODEL (Retrains GMM & overwrites gmm_model.pkl)
    run_step("cluster_engine_actual.py")
    
    # 4. JSON EXPORT (Validates output)
    run_step("serialize_output.py")
    
    print(f"\n{'='*60}")
    print(f"PIPELINE COMPLETE. System refreshed.")
    print(f"{'='*60}")