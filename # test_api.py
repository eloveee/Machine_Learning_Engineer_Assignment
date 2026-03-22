# test_api.py

import requests
import json

# Base URL
base_url = "http://localhost:8000"

# Test health endpoint
def test_health():
    response = requests.get(f"{base_url}/health")
    print("Health Check:", response.json())

# Test single prediction
def test_predict():
    # Premium center example
    premium_center = {
        "internalFacilitiesCount": 12,
        "hospitals_10km": 5,
        "pharmacies_10km": 8,
        "facilityDiversity_10km": 0.9,
        "facilityDensity_10km": 0.8
    }
    
    response = requests.post(
        f"{base_url}/predict",
        json=premium_center
    )
    print("\nPremium Center Prediction:")
    print(json.dumps(response.json(), indent=2))
    
    # Basic center example
    basic_center = {
        "internalFacilitiesCount": 3,
        "hospitals_10km": 1,
        "pharmacies_10km": 1,
        "facilityDiversity_10km": 0.3,
        "facilityDensity_10km": 0.2
    }
    
    response = requests.post(
        f"{base_url}/predict",
        json=basic_center
    )
    print("\nBasic Center Prediction:")
    print(json.dumps(response.json(), indent=2))

# Test batch prediction
def test_batch_predict():
    centers = [
        {
            "internalFacilitiesCount": 10,
            "hospitals_10km": 4,
            "pharmacies_10km": 6,
            "facilityDiversity_10km": 0.85,
            "facilityDensity_10km": 0.7
        },
        {
            "internalFacilitiesCount": 5,
            "hospitals_10km": 2,
            "pharmacies_10km": 3,
            "facilityDiversity_10km": 0.6,
            "facilityDensity_10km": 0.4
        },
        {
            "internalFacilitiesCount": 2,
            "hospitals_10km": 0,
            "pharmacies_10km": 1,
            "facilityDiversity_10km": 0.2,
            "facilityDensity_10km": 0.1
        }
    ]
    
    response = requests.post(
        f"{base_url}/predict/batch",
        json=centers
    )
    print("\nBatch Prediction:")
    print(json.dumps(response.json(), indent=2))

# Test model info
def test_model_info():
    response = requests.get(f"{base_url}/model/info")
    print("\nModel Info:")
    print(json.dumps(response.json(), indent=2))

if __name__ == "__main__":
    print("Testing Research Center Classification API")
    print("=" * 40)
    
    test_health()
    test_predict()
    test_batch_predict()
    test_model_info()