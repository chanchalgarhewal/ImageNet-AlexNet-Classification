import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from load_dataset import class_to_idx

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.alexnet(weights=None)
model.classifier[6] = nn.Linear(4096, 100)

path = r"D:\ImageNet_Project\Model\alexnet_5000.pth"
model.load_state_dict(torch.load(path, map_location=device, weights_only=True))

model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

image_path = r"D:\ImageNet_Project\Dataset\val.X\n01601694\ILSVRC2012_val_00008495.JPEG"

image = Image.open(image_path).convert("RGB")
image = transform(image).unsqueeze(0).to(device)

with torch.no_grad():
    output = model(image)
    predicted = output.argmax(1).item()

idx_to_class = {v: k for k, v in class_to_idx.items()}
print("Predicted Class:", idx_to_class[predicted])
print("Actual Class:", "n01601694")
print("Prediction Correct:", idx_to_class[predicted] == "n01601694")