
import numpy as np
import torch
import torch.nn as nn
import joblib
from torchvision import models
from sklearn.metrics import accuracy_score

# Load saved features
data = np.load(r"D:\ImageNet_Project\Model\alexnet_features.npz")

X_val = data["X_val"]
y_val = data["y_val"]

# Decision Tree accuracy
tree = joblib.load(
    r"D:\ImageNet_Project\Model\decision_tree_alexnet_features.pkl"
)

tree_predictions = tree.predict(X_val)
tree_accuracy = accuracy_score(y_val, tree_predictions) * 100

# Load AlexNet
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.alexnet(weights=None)
model.classifier[6] = nn.Linear(4096, 100)

state = torch.load(
    r"D:\ImageNet_Project\Model\alexnet_balanced.pth",
    map_location=device
)

model.load_state_dict(state)
model = model.to(device)
model.eval()

# Use AlexNet's final classification layer
alexnet_predictions = []

with torch.no_grad():
    for start in range(0, len(X_val), 32):
        batch = torch.tensor(
            X_val[start:start + 32],
            dtype=torch.float32
        ).to(device)

        outputs = model.classifier[6](batch)
        predictions = outputs.argmax(dim=1)

        alexnet_predictions.extend(
            predictions.cpu().numpy()
        )

alexnet_accuracy = accuracy_score(
    y_val, alexnet_predictions
) * 100

print("\n----- MODEL COMPARISON -----")
print(f"AlexNet Accuracy: {alexnet_accuracy:.2f}%")
print(f"Decision Tree Accuracy: {tree_accuracy:.2f}%")
print("\nComparison completed!")
