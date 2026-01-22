
import urllib.request
import json
import traceback

API_URL = "http://localhost:5001/user_summary/user_alpha"

def test_manual_user():
    print(f"Testing {API_URL}...")
    try:
        with urllib.request.urlopen(API_URL) as response:
            status = response.getcode()
            print(f"Status: {status}")
            
            body = response.read().decode('utf-8')
            try:
                data = json.loads(body)
                print(json.dumps(data, indent=2))
                
                if 'profileDistribution' in data:
                    print(f"Distribution length: {len(data['profileDistribution'])}")
                    if len(data['profileDistribution']) > 0:
                        first = data['profileDistribution'][0]
                        print("First Persone:", first)
                        if 'count' not in first:
                            print("ERROR: 'count' missing in distribution item!")
                        else:
                            print("OK: 'count' found.")
                else:
                    print("ERROR: profileDistribution missing!")

            except json.JSONDecodeError:
                print("Failed to decode JSON response:", body)

    except urllib.error.HTTPError as e:
        print(f"HTTP Error: {e.code}")
        print(e.read().decode('utf-8'))
    except Exception as e:
        traceback.print_exc()

if __name__ == "__main__":
    test_manual_user()
