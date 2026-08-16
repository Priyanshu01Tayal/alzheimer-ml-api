from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import tensorflow as tf
import numpy as np
import io

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model
model = tf.keras.models.load_model("alzheimer_model.keras")

# IMPORTANT:
# This order MUST match the class order used during training.
class_names = [
    "Mild Demented",
    "Moderate Demented",
    "Non Demented",
    "Very Mild Demented"
]


@app.get("/")
def home():
    return {
        "status": "success",
        "message": "Alzheimer ML API is running"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Read uploaded image
    image_bytes = await file.read()

    # Open image and convert to RGB
    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    # Resize exactly as training
    image = image.resize((150, 150))

    # Convert image to NumPy array
    image_array = np.array(
        image,
        dtype=np.float32
    )

    # Add batch dimension
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # DO NOT preprocess_input here.
    # The trained model already contains MobileNetV2 preprocessing.

    # Prediction
    prediction = model.predict(
        image_array,
        verbose=0
    )

    # Get predicted class
    predicted_index = int(
        np.argmax(prediction[0])
    )

    confidence = float(
        prediction[0][predicted_index]
    )

    return {
        "prediction": class_names[predicted_index],
        "confidence": round(confidence, 4)
    }