import io
import json
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import urllib.request

app = FastAPI(title="Image Prediction API", version="1.0")

# 1. Load Pre-trained Model
# We use ResNet50 trained on ImageNet
print("Loading pre-trained ResNet50 model...")
weights = models.ResNet50_Weights.DEFAULT
model = models.resnet50(weights=weights)
model.eval()  # Set model to evaluation mode

# 2. Download and parse ImageNet class labels
LABELS_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
try:
    with urllib.request.urlopen(LABELS_URL) as url:
        categories = [line.decode("utf-8").strip() for line in url.readlines()]
except Exception as e:
    print(f"Warning: Could not download labels, fallback to indices. Error: {e}")
    categories = [f"Class_{i}" for i in range(1000)]

# 3. Define Image Preprocessing Pipeline
# Images must be resized, cropped, converted to tensors, and normalized to match ImageNet stats
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Validate file extension
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
        raise HTTPException(status_code=400, detail="Invalid image format. Supported formats: PNG, JPG, JPEG, WEBP")
    
    try:
        # Read file into memory and open as an image
        request_object_content = await file.read()
        image = Image.open(io.BytesIO(request_object_content)).convert("RGB")
        
        # Preprocess the image and add a batch dimension (B x C x H x W)
        input_tensor = preprocess(image)
        input_batch = input_tensor.unsqueeze(0)
        
        # Run Inference
        with torch.no_grad():
            output = model(input_batch)
            
        # Calculate probabilities using softmax
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        
        # Extract top 3 predictions
        top3_prob, top3_catid = torch.topk(probabilities, 3)
        
        predictions = []
        for i in range(top3_prob.size(0)):
            predictions.append({
                "label": categories[top3_catid[i].item()],
                "confidence": round(top3_prob[i].item() * 100, 2)  # percentage
            })
            
        return JSONResponse(content={
            "filename": file.filename,
            "predictions": predictions
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@app.get("/")
def root():
    return {"message": "Image Prediction API is running. Go to /docs for the interactive API testing page."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)