# app.py

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import numpy as np
import pandas as pd
import joblib
from typing import Dict, List
import uvicorn

# Load the trained model and preprocessing objects
try:
    model = joblib.load('kmeans_model.pkl')
    scaler = joblib.load('scaler.pkl')
    tier_mapping = joblib.load('tier_mapping.pkl')
    
    # Reverse the tier mapping for prediction output
    tier_mapping_reverse = {v: k for k, v in tier_mapping.items()}
    
    print("Model and preprocessing objects loaded successfully!")
except FileNotFoundError as e:
    print(f"Error loading model files: {e}")
    print("Please ensure model files exist in the current directory.")
    model = scaler = tier_mapping = None

# Initialize FastAPI app
app = FastAPI(
    title="Research Center Quality Classification API",
    description="API for classifying research centers into quality tiers based on their infrastructure and healthcare access",
    version="1.0.0"
)

# Define input data model
class ResearchCenterInput(BaseModel):
    internalFacilitiesCount: int = Field(..., ge=0, description="Number of internal facilities (labs, testing units, etc.)")
    hospitals_10km: int = Field(..., ge=0, description="Number of hospitals within 10 km radius")
    pharmacies_10km: int = Field(..., ge=0, description="Number of pharmacies within 10 km radius")
    facilityDiversity_10km: float = Field(..., ge=0, le=1, description="Diversity index of nearby facilities (0-1)")
    facilityDensity_10km: float = Field(..., ge=0, description="Density of nearby facilities per area")
    
    class Config:
        schema_extra = {
            "example": {
                "internalFacilitiesCount": 9,
                "hospitals_10km": 3,
                "pharmacies_10km": 2,
                "facilityDiversity_10km": 0.82,
                "facilityDensity_10km": 0.45
            }
        }

# Define output model
class PredictionOutput(BaseModel):
    predictedCategory: str
    cluster: int
    confidence_score: float
    feature_contributions: Dict[str, float]

# Health check endpoint
@app.get("/")
@app.get("/health")
async def health_check():
    """Check if the API is running and model is loaded."""
    if model is None:
        return {"status": "error", "message": "Model not loaded"}
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
        "available_tiers": list(tier_mapping.values())
    }

# Prediction endpoint
@app.post("/predict", response_model=PredictionOutput)
async def predict(center: ResearchCenterInput):
    """
    Predict the quality tier of a research center based on its features.
    
    Features:
    - internalFacilitiesCount: Number of internal facilities
    - hospitals_10km: Number of hospitals within 10km
    - pharmacies_10km: Number of pharmacies within 10km
    - facilityDiversity_10km: Diversity index (0-1)
    - facilityDensity_10km: Facility density
    
    Returns the predicted quality tier (Premium, Standard, or Basic).
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the model first.")
    
    try:
        # Convert input to DataFrame
        input_data = pd.DataFrame([{
            'internalFacilitiesCount': center.internalFacilitiesCount,
            'hospitals_10km': center.hospitals_10km,
            'pharmacies_10km': center.pharmacies_10km,
            'facilityDiversity_10km': center.facilityDiversity_10km,
            'facilityDensity_10km': center.facilityDensity_10km
        }])
        
        # Scale the input data
        input_scaled = scaler.transform(input_data)
        
        # Predict cluster
        cluster = model.predict(input_scaled)[0]
        
        # Get cluster probabilities (distance-based confidence)
        distances = model.transform(input_scaled)[0]
        
        # Convert distances to similarity scores (inverse distance)
        similarities = 1 / (1 + distances)
        confidence = similarities[cluster] / similarities.sum()
        
        # Map to quality tier
        quality_tier = tier_mapping[cluster]
        
        # Calculate feature contributions (how each feature compares to cluster centroids)
        centroids = scaler.inverse_transform(model.cluster_centers_)
        feature_names = ['internalFacilitiesCount', 'hospitals_10km', 'pharmacies_10km', 
                        'facilityDiversity_10km', 'facilityDensity_10km']
        
        contributions = {}
        for i, feature in enumerate(feature_names):
            feature_value = input_data[feature].values[0]
            centroid_value = centroids[cluster, i]
            # Calculate how this feature compares to cluster average
            if centroid_value > 0:
                contribution = (feature_value - centroid_value) / centroid_value
            else:
                contribution = 0
            contributions[feature] = round(float(contribution), 3)
        
        return PredictionOutput(
            predictedCategory=quality_tier,
            cluster=int(cluster),
            confidence_score=round(float(confidence), 3),
            feature_contributions=contributions
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# Batch prediction endpoint
@app.post("/predict/batch")
async def predict_batch(centers: List[ResearchCenterInput]):
    """
    Predict quality tiers for multiple research centers in batch.
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the model first.")
    
    try:
        # Convert list of inputs to DataFrame
        input_list = []
        for center in centers:
            input_list.append({
                'internalFacilitiesCount': center.internalFacilitiesCount,
                'hospitals_10km': center.hospitals_10km,
                'pharmacies_10km': center.pharmacies_10km,
                'facilityDiversity_10km': center.facilityDiversity_10km,
                'facilityDensity_10km': center.facilityDensity_10km
            })
        
        input_data = pd.DataFrame(input_list)
        
        # Scale the input data
        input_scaled = scaler.transform(input_data)
        
        # Predict clusters
        clusters = model.predict(input_scaled)
        
        # Prepare results
        results = []
        for i, cluster in enumerate(clusters):
            results.append({
                "input_index": i,
                "predictedCategory": tier_mapping[cluster],
                "cluster": int(cluster)
            })
        
        return {"predictions": results}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")

# Model info endpoint
@app.get("/model/info")
async def model_info():
    """Get information about the trained model."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": "K-Means Clustering",
        "n_clusters": model.n_clusters,
        "n_features": model.n_features_in_,
        "feature_names": ['internalFacilitiesCount', 'hospitals_10km', 'pharmacies_10km', 
                         'facilityDiversity_10km', 'facilityDensity_10km'],
        "quality_tiers": list(tier_mapping.values()),
        "cluster_centers": scaler.inverse_transform(model.cluster_centers_).tolist()
    }

# Run the API
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)