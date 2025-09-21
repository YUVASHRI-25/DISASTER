import gradio as gr
import numpy as np
from pathlib import Path
from tensorflow.keras.models import load_model
from PIL import Image
import json

# -------------------- Paths --------------------
MODEL_PATH = r"E:\PYTHON\DISASTER_CNN\DisasterModel.keras"   # <- saved model
TRAIN_DIR  = Path(r"E:\PYTHON\CNN\seg_train\seg_train")       # dataset folder
IMG_SIZE   = (150, 150)

# -------------------- Load model --------------------
model = load_model(MODEL_PATH)

# -------------------- Load class labels --------------------
try:
    with open("class_names.json") as f:
        labels = json.load(f)
except:
    labels = sorted([p.name for p in TRAIN_DIR.iterdir() if p.is_dir()])

print("Classes:", labels)   # should be: ['cyclone', 'earthquake', 'flood', 'wildfire']

# -------------------- Prediction function --------------------
def predict_single(img):
    img = img.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype="float32")
    arr = np.expand_dims(arr, 0)

    preds = model.predict(arr)
    probs = preds[0]

    # return dict {class_name: probability}
    prob_dict = {labels[i]: float(probs[i]) for i in range(len(labels))}
    return prob_dict

# -------------------- Gradio UI --------------------
iface = gr.Interface(
    fn=predict_single,
    inputs=gr.Image(type="pil", label="Upload Disaster Image"),
    outputs=gr.Label(num_top_classes=4),   # Only probabilities shown
    title="🌪️ Natural Disaster Image Classifier",
    description="Upload an image of a cyclone, earthquake, flood, or wildfire — the model predicts the most likely disaster type."
)

if __name__ == "__main__":
    iface.launch()
