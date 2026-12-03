import torch
import torch.nn as nn
from torchvision import models
from balanced_training import balanced_dataset
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

loader = DataLoader(balanced_dataset, batch_size=8, shuffle=True)

model = models.alexnet(weights=None)
model.classifier[6] = nn.Linear(4096, 100)
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

images, labels = next(iter(loader))
images = images.to(device)
labels = labels.to(device)

before = model.classifier[6].weight.detach().clone()

outputs = model(images)
loss = criterion(outputs, labels)

optimizer.zero_grad()
loss.backward()
optimizer.step()

after = model.classifier[6].weight.detach()

print("Loss:", loss.item())
print("Weights changed:", not torch.equal(before, after))
print("Gradient exists:", model.classifier[6].weight.grad is not None)