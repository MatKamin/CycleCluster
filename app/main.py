import time
import os
import sys

# Ensure we run in the app directory so relative paths (../data) work
os.chdir(os.path.dirname(os.path.abspath(__file__)))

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
    
    skip_gen = "--skip-generation" in sys.argv
    
    if not skip_gen:
        # 1. GENERATE DATA (Creates labeled_test_data.csv with Weather columns)
        run_step("generate_data.py")
        
        # 2. FEATURE ENGINEERING (Calculates 'rain_ride_ratio')
        run_step("feature_engineering.py")
    else:
        print("Skipping data generation and feature engineering (using existing CSV)...")
        
    # 2.5 MERGE SIMULATED DATA (FR-11)
    run_step("../helpers/merge_simulated_data.py")
    
    # 3. CLUSTERING MODEL (Retrains GMM & overwrites gmm_model.pkl)
    run_step("cluster_engine_actual.py")
    
    # 4. JSON EXPORT (Validates output)
    run_step("serialize_output.py")
    
    print(f"\n{'='*60}")
    print(f"PIPELINE COMPLETE. System refreshed.")
    print(f"{'='*60}")