from django.shortcuts import render
from django.contrib.auth.decorators import login_required
from .models import Prediction
from django.db.models import Count

from .models import Prediction
from django.core.files.storage import FileSystemStorage

import base64
import numpy as np
import cv2
from django.http import JsonResponse

from ultralytics import YOLO

model_path = 'model/best.pt'
model = YOLO(model_path)

def predict_emotion(img_path):
    results = model.predict(source=img_path, conf=0.0, verbose=False)
    
    for r in results:
        probs = r.probs
        top1_idx = probs.top1
        emotion_label = r.names[top1_idx]
        confidence_score = probs.top1conf.item()

        return emotion_label, confidence_score

@login_required
def dashboard_view(request):
    return render(request, 'dashboard/dashboard.html')

@login_required
def predict_view(request):
    result = None

    if request.method == "POST" and request.FILES.get('image'):
        image = request.FILES['image']

        # Save uploaded image temporarily
        fs = FileSystemStorage()
        filename = fs.save(image.name, image)
        file_path = fs.path(filename)

        # Run prediction
        emotion_label, confidence_score = predict_emotion(file_path)

        # Save to DB
        Prediction.objects.create(
            user=request.user,
            input_file=image,
            predicted_class=emotion_label,
            confidence=confidence_score
        )

        result = f"{emotion_label.upper()} ({confidence_score:.4f})"

    return render(request, 'dashboard/predict.html', {"result": result})

@login_required
def history_view(request):
    qs = Prediction.objects.filter(user=request.user)

    # Count per class
    class_counts = qs.values('predicted_class').annotate(count=Count('id'))

    labels = [item['predicted_class'] for item in class_counts]
    data = [item['count'] for item in class_counts]

    return render(request, 'dashboard/history.html', {'labels': labels,'data': data,})

@login_required
def profile_page(request):
    profile = request.user.profile
    return render(request, 'dashboard/profile.html', {'profile': profile})

@login_required
def my_predictions(request):
    predictions = Prediction.objects.filter(user=request.user)
    return render(request, 'dashboard/my_predictions.html', {'predictions': predictions})

@login_required
def live_camera_view(request):
    return render(request, 'dashboard/live_camera.html')

@login_required
def predict_frame(request):
    if request.method == "POST":
        data = request.POST.get('frame')

        # Decode base64 image
        format, imgstr = data.split(';base64,') 
        img_bytes = base64.b64decode(imgstr)
        
        np_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        # Save temp image
        temp_path = "temp_frame.jpg"
        cv2.imwrite(temp_path, img)

        # Run prediction
        emotion, confidence = predict_emotion(temp_path)

        return JsonResponse({
            "emotion": emotion,
            "confidence": confidence
        })