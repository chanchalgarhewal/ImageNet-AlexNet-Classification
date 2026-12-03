import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from load_dataset import train_dataset
from torch.utils.data import DataLoader, Subset

small_dataset = Subset(train_dataset, range(5000))
train_loader = DataLoader(small_dataset, batch_size=8, shuffle=True)

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# AlexNet model
model = models.alexnet(weights=None)
model.classifier[6] = nn.Linear(4096, 100)
model = model.to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(
    model.parameters(),
    lr=0.001,
    momentum=0.9
)

# Training
epochs = 1

for epoch in range(epochs):
    model.train()
    running_loss = 0

    for i, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if (i + 1) % 500 == 0:
            print(f"Batch [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}")

    
print("Epoch:", epoch + 1)
print("Training Loss:", running_loss / len(train_loader))

# Save trained model
torch.save(
    model.state_dict(),
    r"D:\ImageNet_Project\Model\alexnet_5000.pth"
)

# Save training loss
with open(r"D:\ImageNet_Project\Results\training_loss.txt", "w") as f:
    f.write(str(running_loss / len(train_loader)))

print("Model and training loss saved successfully!")
