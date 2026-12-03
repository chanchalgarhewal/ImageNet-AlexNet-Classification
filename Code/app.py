
import json
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path

# Page settings
st.set_page_config(
    page_title="ImageNet100 Classifier",
    page_icon="🖼️",
    layout="wide"
)

st.title("ImageNet100 Image Classification")
st.write("AlexNet vs Decision Tree")

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "Dataset"
MODEL_PATH = BASE_DIR / "Model" / "alexnet_balanced.pth"
LABEL_PATH = Path(__file__).resolve().parent / "Labels.json"

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Get class names
with open(LABEL_PATH, "r") as f:
    label_names = json.load(f)

class_names = sorted(label_names.keys())


# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load trained AlexNet
@st.cache_resource
def load_model():
    model = models.alexnet(weights=None)
    model.classifier[6] = nn.Linear(4096, 100)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model


# Image upload
st.subheader("Upload an Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        width=300
    )

    st.success("Image uploaded successfully!")

    if st.button("Predict Image"):

        model = load_model()

        input_tensor = transform(image)
        input_tensor = input_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)

            top5_prob, top5_indices = torch.topk(
                probabilities, 5, dim=1
            )

        # Predicted class
        predicted_index = top5_indices[0][0].item()
        predicted_id = class_names[predicted_index]
        predicted_name = label_names[predicted_id]

        st.subheader("AlexNet Prediction")

        st.success(
            f"Predicted Class: {predicted_name}"
        )

        confidence = top5_prob[0][0].item() * 100

        st.write(
            f"Confidence: {confidence:.2f}%"
        )

        # Top 5 predictions
        st.subheader("Top 5 Predictions")

        for prob, index in zip(
            top5_prob[0], top5_indices[0]
        ):
            class_id = class_names[index.item()]
            class_name = label_names[class_id]

            st.write(
                f"{class_name}: {prob.item() * 100:.2f}%"
            )


# Model accuracy
st.subheader("Model Accuracy")

col1, col2 = st.columns(2)

with col1:
    st.metric("AlexNet Accuracy", "47.80%")

with col2:
    st.metric("Decision Tree Accuracy", "1.60%")
