from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import socketio
import uvicorn
import base64
import io
import os
from PIL import Image
import torch
import torchvision.transforms as transforms
import torchvision.models as models
import torch.nn as nn
from pydantic import BaseModel
import pandas as pd
import joblib
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(title="Plant Health AI Server")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Socket.IO
sio = socketio.AsyncServer(
    async_mode='asgi',
    cors_allowed_origins='*',
    ping_timeout=30000
)

# Create Socket.IO ASGI app
socket_app = socketio.ASGIApp(sio, app)

# =============================================================================
# LOAD XGBOOST MODEL FOR ENVIRONMENTAL DATA
# =============================================================================
try:
    xgb_model = joblib.load("plant_health_model_xgb.pkl")
    label_encoder = joblib.load("label_encoder.pkl")
    logger.info("🟢 XGBoost model and label encoder loaded successfully")
except Exception as e:
    logger.error(f"🔴 Error loading XGBoost model: {e}")
    xgb_model = None
    label_encoder = None

# =============================================================================
# LOAD CNN MODELS FOR IMAGE CLASSIFICATION
# =============================================================================
# Image transforms (same as training!)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load models from models_img directory
models_dir = "models_img"
loaded_models = {}
cnn_models = {}  # For backward compatibility

try:
    if os.path.exists(models_dir):
        for file in os.listdir(models_dir):
            if not file.endswith(".pth"):
                continue

            plant_name = file.replace(".pth", "").lower()
            pth_path = os.path.join(models_dir, file)

            logger.info(f"Loading: {plant_name}")

            # Load state dict
            state_dict = torch.load(pth_path, map_location="cpu", weights_only=False)

            # Detect number of classes
            fc_weight = state_dict["fc.weight"]
            num_classes = fc_weight.shape[0]
            logger.info(f" → Detected {num_classes} classes")

            # Create ResNet18 with correct head
            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, num_classes)

            # Load weights
            model.load_state_dict(state_dict)
            model.eval()

            loaded_models[plant_name] = model
            cnn_models[plant_name] = model  # For backward compatibility

        logger.info(f"🟢 All CNN models loaded: {list(loaded_models.keys())}")
    else:
        logger.warning(f"🔶 Models directory '{models_dir}' not found")
        
except Exception as e:
    logger.error(f"🔴 Error loading CNN models: {e}")

# =============================================================================
# SOCKET.IO EVENT HANDLERS
# =============================================================================
@sio.event
async def connect(sid, environ):
    logger.info(f"✅ Client connected: {sid}")

@sio.event
async def disconnect(sid):
    logger.info(f"❌ Client disconnected: {sid}")

@sio.event
async def classify_image(sid, data):
    """Handle image classification requests via Socket.IO"""
    try:
        logger.info(f"📨 Received image classification request from {sid}")
        
        image_data = data.get('image')
        request_id = data.get('request_id')
        plant_type = data.get('plant_type', list(loaded_models.keys())[0] if loaded_models else 'apple')  # Default to first available model
        
        if not image_data:
            await sio.emit('classification_error', {
                'error': 'No image data provided',
                'request_id': request_id
            }, room=sid)
            return
        
        if plant_type not in loaded_models:
            await sio.emit('classification_error', {
                'error': f'Invalid plant type: {plant_type}. Available: {list(loaded_models.keys())}',
                'request_id': request_id
            }, room=sid)
            return
        
        # Perform image classification
        result = await classify_image_cnn(image_data, plant_type)
        result['request_id'] = request_id
        result['plant_type'] = plant_type
        
        # Send result back to specific client
        await sio.emit(f'classification_result_{request_id}', result, room=sid)
        logger.info(f"✅ Image classification completed for {sid}, plant: {plant_type}")
        
    except Exception as e:
        error_result = {
            'success': False,
            'error': str(e),
            'request_id': data.get('request_id'),
            'plant_type': data.get('plant_type', 'unknown')
        }
        await sio.emit(f'classification_result_{data.get("request_id")}', error_result, room=sid)
        logger.error(f"❌ Image classification error for {sid}: {e}")

@sio.event
async def predict_environment(sid, data):
    """Handle environmental data prediction via Socket.IO"""
    try:
        logger.info(f"📊 Received environmental prediction request from {sid}")
        
        request_id = data.get('request_id')
        env_data = data.get('environment_data')
        
        if not env_data:
            await sio.emit('prediction_error', {
                'error': 'No environmental data provided',
                'request_id': request_id
            }, room=sid)
            return
        
        # Perform environmental prediction
        result = await predict_environmental_health(env_data)
        result['request_id'] = request_id
        
        # Send result back to specific client
        await sio.emit(f'environment_result_{request_id}', result, room=sid)
        logger.info(f"✅ Environmental prediction completed for {sid}")
        
    except Exception as e:
        error_result = {
            'success': False,
            'error': str(e),
            'request_id': data.get('request_id')
        }
        await sio.emit(f'environment_result_{data.get("request_id")}', error_result, room=sid)
        logger.error(f"❌ Environmental prediction error for {sid}: {e}")

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
async def classify_image_cnn(image_data: str, plant_type: str):
    """Classify image using CNN model"""
    try:
        # Convert base64 to image
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Transform image
        image_tensor = transform(image).unsqueeze(0)
        
        # Get model and predict
        model = loaded_models[plant_type]
        
        with torch.no_grad():
            output = model(image_tensor)
            predicted_class = int(torch.argmax(output, dim=1))
            probabilities = torch.nn.functional.softmax(output, dim=1)
            confidence = float(probabilities[0][predicted_class])
        
        return {
            "success": True,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "plant_type": plant_type,
            "model_type": "cnn"
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "plant_type": plant_type,
            "model_type": "cnn"
        }

async def predict_environmental_health(env_data: dict):
    """Predict plant health from environmental data"""
    try:
        if xgb_model is None or label_encoder is None:
            return {
                "success": False,
                "error": "XGBoost model not loaded"
            }
        
        # Convert to DataFrame
        df = pd.DataFrame([[
            env_data.get("Soil_Moisture", 0),
            env_data.get("Ambient_Temperature", 0),
            env_data.get("Soil_Temperature", 0),
            env_data.get("Humidity", 0),
            env_data.get("Light_Intensity", 0),
            env_data.get("Soil_pH", 0),
            env_data.get("Nitrogen_Level", 0),
            env_data.get("Phosphorus_Level", 0),
            env_data.get("Potassium_Level", 0),
            env_data.get("Chlorophyll_Content", 0),
            env_data.get("Electrochemical_Signal", -140)
        ]], columns=[
            "Soil_Moisture", "Ambient_Temperature", "Soil_Temperature",
            "Humidity", "Light_Intensity", "Soil_pH", "Nitrogen_Level",
            "Phosphorus_Level", "Potassium_Level", "Chlorophyll_Content",
            "Electrochemical_Signal"
        ])
        
        # Predict
        pred_encoded = xgb_model.predict(df)[0]
        pred_label = label_encoder.inverse_transform([pred_encoded])[0]
        
        return {
            "success": True,
            "prediction": pred_label,
            "model_type": "xgboost"
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "model_type": "xgboost"
        }

def predict_image(model, image_tensor):
    """Helper function for image prediction"""
    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs, 1)
    return predicted.item()

# =============================================================================
# HTTP ENDPOINTS
# =============================================================================
class PlantData(BaseModel):
    Soil_Moisture: float
    Ambient_Temperature: float
    Soil_Temperature: float
    Humidity: float
    Light_Intensity: float
    Soil_pH: float
    Nitrogen_Level: float
    Phosphorus_Level: float
    Potassium_Level: float
    Chlorophyll_Content: float
    Electrochemical_Signal: float = -140

@app.post("/predict/env")
def predict_plant_health(data: PlantData):
    """HTTP endpoint for environmental prediction"""
    if xgb_model is None:
        raise HTTPException(status_code=500, detail="XGBoost model not loaded")
    
    df = pd.DataFrame([[
        data.Soil_Moisture, data.Ambient_Temperature, data.Soil_Temperature,
        data.Humidity, data.Light_Intensity, data.Soil_pH, data.Nitrogen_Level,
        data.Phosphorus_Level, data.Potassium_Level, data.Chlorophyll_Content,
        data.Electrochemical_Signal
    ]], columns=[
        "Soil_Moisture", "Ambient_Temperature", "Soil_Temperature",
        "Humidity", "Light_Intensity", "Soil_pH", "Nitrogen_Level",
        "Phosphorus_Level", "Potassium_Level", "Chlorophyll_Content",
        "Electrochemical_Signal"
    ])

    pred_encoded = xgb_model.predict(df)[0]
    pred_label = label_encoder.inverse_transform([pred_encoded])[0]

    return {"prediction": pred_label}

# Dynamic endpoints for each plant CNN model
@app.post("/predict/{plant_name}")
async def predict_plant(plant_name: str, file: UploadFile = File(...)):
    """HTTP endpoint for image classification"""
    plant_name = plant_name.lower()

    if plant_name not in loaded_models:
        raise HTTPException(status_code=404, detail=f"Plant model '{plant_name}' not found. Available models: {list(loaded_models.keys())}")

    model = loaded_models[plant_name]

    try:
        # Load image
        img_bytes = await file.read()
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        # Preprocess
        tensor = transform(image).unsqueeze(0)

        # Predict
        with torch.no_grad():
            output = model(tensor)
            predicted_class = int(torch.argmax(output, dim=1))
            probabilities = torch.nn.functional.softmax(output, dim=1)
            confidence = float(probabilities[0][predicted_class])

        return {
            "plant": plant_name,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "success": True
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Health check endpoint
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "xgboost_loaded": xgb_model is not None,
        "cnn_models_loaded": len(loaded_models) > 0,
        "loaded_cnn_models": list(loaded_models.keys()),
        "total_models": len(loaded_models)
    }

# Socket.IO connection test endpoint
@app.get("/socket-test")
async def socket_test():
    return {
        "message": "Socket.IO server is running",
        "connected_clients": len(sio.manager.rooms.get('/', {})) if hasattr(sio, 'manager') else 0
    }

# Root endpoint
@app.get("/")
async def root():
    return {
        "message": "Plant Health AI Server",
        "version": "1.0",
        "endpoints": {
            "environment_prediction": "/predict/env",
            "image_classification": "/predict/{plant_name}",
            "health_check": "/health",
            "socket_test": "/socket-test"
        },
        "available_plant_models": list(loaded_models.keys())
    }

# =============================================================================
# MAIN ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    uvicorn.run(
        socket_app,  # Use socket_app instead of app for Socket.IO support
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )