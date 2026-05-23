from ultralytics import YOLO
import torch

model_path = 'best.pt'
model = YOLO(model_path)

def predict_emotion_console(img_path):
    results = model.predict(source=img_path, conf=0.0, verbose=False)
    
    for r in results:
        probs = r.probs
        top1_idx = probs.top1
        emotion_label = r.names[top1_idx]
        confidence_score = probs.top1conf.item()
        
        # 3. Print Results to Console
        print("-" * 30)
        print(f"IMAGE: {img_path.split('/')[-1]}")
        print(f"PREDICTED EMOTION: {emotion_label.upper()}")
        print(f"CONFIDENCE:        {confidence_score:.4f}")
        print("-" * 30)
        
test_image = r'test\surprised\im1.png'
predict_emotion_console(test_image)