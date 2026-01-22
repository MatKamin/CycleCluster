
import urllib.request
import json
import os

API_URL = "http://localhost:5001/predict"

def test_predict():
    print("Testing /predict...")
    
    payload = {
        "userId": "debug_user",
        "trips": [{
            "tripId": "debug_trip",
            "waypoints": [
                {
                    "timestamp": "2026-06-01T12:00:00",
                    "gpsSpeedKmh": 25.0,
                    "accelerometerX": 0.1, "accelerometerY": 0.1, "accelerometerZ": 1.0,
                    "gyroX": 0.0, "gyroY": 0.0, "gyroZ": 0.0,
                    "gpsLat": 48.20, "gpsLon": 16.37
                }
            ] * 10 
        }]
    }
    
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(API_URL, data=data, headers={'Content-Type': 'application/json'})
    
    try:
        with urllib.request.urlopen(req) as response:
            print(f"Status: {response.getcode()}")
            body = response.read().decode('utf-8')
            print("Response:", body)
            
            # Check DB file
            db_path = "data/trip_database.json"
            if os.path.exists(db_path):
                with open(db_path, 'r') as f:
                    content = f.read()
                    print(f"DB Content ({len(content)} bytes): {content[:100]}...")
            else:
                print("DB File not found.")
                
    except urllib.error.HTTPError as e:
        print(f"HTTP Error: {e.code}")
        print(e.read().decode('utf-8'))
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_predict()
