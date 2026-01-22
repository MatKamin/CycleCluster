
import urllib.request
import json
import traceback

API_BASE = "http://localhost:5001"
USER_ID = "gdpr_test_user"

def test_erasure():
    print(f"Testing Erasure (NFR-04) for {USER_ID}...")
    
    # 1. Create a dummy trip for this user
    print(f"1. Creating records for {USER_ID}...")
    payload = {
        "userId": USER_ID,
        "trips": [{
            "tripId": "gdpr_trip_01",
            "waypoints": [
                {"timestamp": "2026-06-01T12:00:00", "gpsSpeedKmh": 20.0}
            ] * 10
        }]
    }
    req = urllib.request.Request(f"{API_BASE}/predict", data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    try:
        urllib.request.urlopen(req)
        print("   Creates successful.")
    except:
        traceback.print_exc()
        return

    # 2. Verify User Exists
    print(f"2. Verifying user exists in /users...")
    try:
        with urllib.request.urlopen(f"{API_BASE}/users") as res:
            users = json.loads(res.read().decode())
            if USER_ID in users:
                print(f"   Success: {USER_ID} found in list.")
            else:
                print(f"   FAILURE: {USER_ID} not found after creation.")
                return
    except:
        traceback.print_exc()
        return

    # 3. Send DELETE Request
    print(f"3. Sending DELETE /users/{USER_ID}...")
    req = urllib.request.Request(f"{API_BASE}/users/{USER_ID}", method='DELETE')
    try:
        with urllib.request.urlopen(req) as res:
            print(f"   Response Code: {res.getcode()}")
            print(f"   Body: {res.read().decode()}")
    except:
        traceback.print_exc()
        return

    # 4. Verify User is Gone
    print(f"4. Verifying user is GONE from /users...")
    try:
        with urllib.request.urlopen(f"{API_BASE}/users") as res:
            users = json.loads(res.read().decode())
            if USER_ID not in users:
                print(f"   SUCCESS: {USER_ID} is no longer in the list.")
            else:
                print(f"   FAILURE: {USER_ID} still exists!")
    except:
        traceback.print_exc()

if __name__ == "__main__":
    test_erasure()
