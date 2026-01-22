
import urllib.request
import json
import random
from datetime import datetime, timedelta

API_URL = "http://localhost:5001/predict"

def test_prediction_with_gps():
    print("Testing /predict with GPS data...")
    
    waypoints = []
    base_time = datetime.utcnow()
    
    for i in range(10):
        waypoints.append({
            "timestamp": (base_time + timedelta(seconds=i)).isoformat() + "Z",
            "gpsSpeedKmh": random.uniform(10, 25),
            "accelerometerZ": 1.0,
            "gyroX": 0.0, "gyroY": 0.0, "gyroZ": 0.0,
            "gpsLat": 48.20 + (i * 0.0001),
            "gpsLon": 16.37 + (i * 0.0001)
        })
        
    payload = {
        "userId": "test_user_gps",
        "trips": [{
            "tripId": "test_trip_001",
            "waypoints": waypoints
        }]
    }
    
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(API_URL, data=data, headers={'Content-Type': 'application/json'})
    
    try:
        with urllib.request.urlopen(req) as response:
            status_code = response.getcode()
            response_body = response.read().decode('utf-8')
            print(f"Status Code: {status_code}")
            if status_code == 200:
                print("Response:", json.dumps(json.loads(response_body), indent=2))
                print("SUCCESS: GPS data accepted.")
            else:
                print("ERROR:", response_body)
            
    except urllib.error.URLError as e:
        print(f"Request Failed: {e}")

if __name__ == "__main__":
    test_prediction_with_gps()
