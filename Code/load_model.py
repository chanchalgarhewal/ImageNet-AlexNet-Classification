import torch
import torch.nn as nn
from torchvision import models

# AlexNet architecture
model = models.alexnet(weights=None)
model.classifier[6] = nn.Linear(4096, 100)

# Load trained weights
path = r"D:\ImageNet_Project\Model\alexnet_epoch1.pth"
state = torch.load(path, map_location="cpu", weights_only=True)

model.load_state_dict(state)
model.eval()

print("AlexNet model loaded successfully!")
print("Number of classes: 100")