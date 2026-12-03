
import torch
import torch.nn as nn
import numpy as np
import joblib

from PIL import Image
from torchvision import models
from collections import defaultdict
from sklearn.metrics import accuracy_score

from load_dataset import val_dataset

# Select same 5 images per class
class_images = defaultdict(list)

for image_path, label in val_dataset.samples:
    if len(class_images[label]) < 5:
        class_images[label].append((image_path, label))

samples = [
    item
    for items in class_images.values()
    for item in items
]

print("Common validation images:", len(samples))

# Prepare data for both models
X_tree = []
X_alexnet = []
y_true = []

for image_path, label in samples:
    image = Image.open(image_path).convert("RGB")

    # Decision Tree: 32x32 grayscale
    gray = image.convert("L").resize((32, 32))
    X_tree.append(np.array(gray).flatten())

    # AlexNet: 224x224 tensor
    tensor = val_dataset.transform(image)
    X_alexnet.append(tensor)

    y_true.append(label)

X_tree = np.array(X_tree)
X_alexnet = torch.stack(X_alexnet)
y_true = np.array(y_true)

# Load Decision Tree
tree = joblib.load(
    r"D:\ImageNet_Project\Model\decision_tree.pkl"
)

tree_predictions = tree.predict(X_tree)
tree_accuracy = accuracy_score(y_true, tree_predictions) * 100

# Load AlexNet
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

alexnet = models.alexnet(weights=None)
alexnet.classifier[6] = nn.Linear(4096, 100)

checkpoint = torch.load(
    r"D:\ImageNet_Project\Model\alexnet_balanced.pth",
    map_location=device,
    weights_only=True
)

alexnet.load_state_dict(checkpoint)
alexnet = alexnet.to(device)
alexnet.eval()

alexnet_predictions = []

with torch.no_grad():
    for i in range(0, len(X_alexnet), 32):
        batch = X_alexnet[i:i+32].to(device)
        outputs = alexnet(batch)
        predictions = outputs.argmax(1).cpu().numpy()
        alexnet_predictions.extend(predictions)

alexnet_accuracy = accuracy_score(
    y_true, alexnet_predictions
) * 100

# Display comparison
print("\n--- Model Comparison ---")
print(f"AlexNet Accuracy: {alexnet_accuracy:.2f}%")
print(f"Decision Tree Accuracy: {tree_accuracy:.2f}%")

# Save results
with open(
    r"D:\ImageNet_Project\Results\model_comparison.txt", "w"
) as f:
    f.write(f"AlexNet Accuracy: {alexnet_accuracy:.2f}%\n")
    f.write(f"Decision Tree Accuracy: {tree_accuracy:.2f}%\n")

print("\nComparison results saved successfully!")
