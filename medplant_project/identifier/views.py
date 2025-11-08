from django.shortcuts import render

# Create your views here

import os
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b0
from PIL import Image

from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.forms import UserCreationForm, AuthenticationForm
from django.contrib.auth.decorators import login_required
from django.urls import reverse
from .models import PlantPrediction
from .forms import ImageUploadForm
from django.conf import settings
#import requests for information

import requests


# Load trained model (adjust path to your .pkl)
MODEL_PATH = os.path.join(
    settings.BASE_DIR,
    'identifier',
    'ml_model',
    'medplant_model.pkl'
)

with open(MODEL_PATH, 'rb') as f:
    model_data = torch.load(f, map_location='cpu')

num_classes = model_data['num_classes']
class_names = model_data['class_names']
mean = model_data['mean']
std = model_data['std']
input_size = model_data['input_size']

model = efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
model.load_state_dict(model_data['model_state_dict'])
model.eval()

infer_transform = transforms.Compose([
    transforms.Resize(input_size + 32),
    transforms.CenterCrop(input_size),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])


# Authentication Views

def register(request):
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            form.save()
            return redirect('identifier:login')
    else:
        form = UserCreationForm()
    return render(request, 'register.html', {'form': form})

def user_login(request):
    if request.method == 'POST':
        form = AuthenticationForm(request=request, data=request.POST)
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            return redirect('identifier:upload')
    else:
        form = AuthenticationForm()
    return render(request, 'login.html', {'form': form})

@login_required
def user_logout(request):
    logout(request)
    return redirect('identifier:login')


# Prediction function

def predict_plant(image_path):
    image = Image.open(image_path).convert('RGB')
    image_tensor = infer_transform(image)
    image_tensor = image_tensor.unsqueeze(0)
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)
        predicted_class = class_names[predicted_idx.item()]
        confidence_score = confidence.item()
    return predicted_class, confidence_score

def fetch_plant_info_from_wikipedia(plant_name):
    # Use the REST summary endpoint for a clean intro
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{plant_name}"
    headers = {"User-Agent": "MedPlantApp/1.0 (contact@example.com)"}
    r = requests.get(url, headers=headers, timeout=8)
    if r.status_code == 200:
        data = r.json()
        # Prefer extract (plain text); fall back to description
        text = data.get("extract") or data.get("description") or ""
        return text.strip()[:1200]  # trim to a safe length for your DB
    return ""


@login_required
def upload_image(request):
    if request.method == 'POST':
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            # Create object but delay committing so we can enrich fields
            prediction_obj = form.save(commit=False)
            prediction_obj.save()  # save first to get file path

            # Run model prediction
            image_path = prediction_obj.image.path
            predicted_class, confidence_score = predict_plant(image_path)  # confidence 0..1

            # Convert to percentage for storage/display
            confidence_score_pct = confidence_score * 100.0

            # Assign predicted fields
            prediction_obj.predicted_class = predicted_class
            prediction_obj.confidence_score = confidence_score_pct

            # Business rule: 30% threshold
            CONFIDENCE_THRESHOLD = 0.30  # 30%

            if confidence_score >= CONFIDENCE_THRESHOLD:
                # Try to fetch info text for the detected plant
                info_text = fetch_plant_info_from_wikipedia(predicted_class)
                if info_text:
                    prediction_obj.is_medicinal = True
                    prediction_obj.plant_info = info_text
                else:
                    prediction_obj.is_medicinal = True
                    prediction_obj.plant_info = "Information about this plant will be added soon."
            else:
                prediction_obj.is_medicinal = False
                prediction_obj.plant_info = "May not be a medicinal plant."

            # Persist enriched record
            prediction_obj.save()

            # Go to result page
            return redirect('identifier:result', pk=prediction_obj.pk)
    else:
        form = ImageUploadForm()

    return render(request, 'upload.html', {'form': form})


@login_required
def show_result(request, pk):
    prediction = PlantPrediction.objects.get(pk=pk)
    confidence_score_pct = prediction.confidence_score  # Read from the model object
    return render(request, 'result.html', {
        'prediction': prediction,
        'confidence_score_pct': confidence_score_pct
    })
