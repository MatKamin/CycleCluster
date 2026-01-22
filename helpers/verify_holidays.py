
import urllib.request
import json
from datetime import datetime

API_URL = "http://localhost:5001/predict"

def test_holiday():
    print("Testing Holiday Detection (Austria)...")
    
    # 2025-05-01 is a Thursday (Weekday), but Labor Day (Holiday) in Austria
    # Should be treated as Weekend (ratio = 1.0)
    trip_time = "2025-05-01T10:00:00" 
    
    waypoints = []
    for i in range(10):
        waypoints.append({
            "timestamp": trip_time, # Simplify: all pts same time for feature check
            "gpsSpeedKmh": 20.0,
            "accelerometerX": 0.0, "accelerometerY": 0.0, "accelerometerZ": 1.0,
            "gyroX": 0.0, "gyroY": 0.0, "gyroZ": 0.0,
            "gpsLat": 48.20, "gpsLon": 16.37
        })
        
    payload = {
        "userId": "test_holiday_user",
        "trips": [{
            "tripId": "trip_holiday",
            "waypoints": waypoints
        }]
    }
    
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(API_URL, data=data, headers={'Content-Type': 'application/json'})
    
    try:
        with urllib.request.urlopen(req) as response:
            if response.getcode() == 200:
                body = json.loads(response.read().decode('utf-8'))
                # In our system: weekend_ratio is mapped to weekdayRideRatio key (legacy name)
                ratio = body['keyMetrics']['weekdayRideRatio']
                print(f"Date: {trip_time[:10]}")
                print(f"Weekend/Holiday Ratio: {ratio}")
                
                if ratio == 1.0:
                    print("SUCCESS: 2025-05-01 (Thursday) was detected as a Holiday (Weekend).")
                else:
                    print(f"FAILURE: Expected ratio 1.0 (Holiday), got {ratio}.")
            else:
                print("Error:", response.read())
    except urllib.error.URLError as e:
        print(f"Request Failed: {e}")

if __name__ == "__main__":
    test_holiday()
