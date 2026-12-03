import torch
import torch.nn as nn
from torchvision import models
from load_dataset import val_loader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.alexnet(weights=None)
model.classifier[6] = nn.Linear(4096, 100)

model.load_state_dict(
    torch.load(
        r"D:\ImageNet_Project\Model\alexnet_balanced.pth",
        map_location=device,
        weights_only=True
    )
)

model = model.to(device)
model.eval()

correct = 0
total = 0

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print("Validation Accuracy:", accuracy, "%")