
import torch
import torch.nn as nn
import numpy as np
import os

from PIL import Image
from torchvision import models
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict

from load_dataset import train_dataset, val_dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


# Select limited images from every class
def select_samples(dataset, images_per_class):
    class_images = defaultdict(list)

    if hasattr(dataset, "datasets"):
        samples = []
        for part in dataset.datasets:
            samples.extend(part.samples)
    else:
        samples = dataset.samples

    for path, label in samples:
        if len(class_images[label]) < images_per_class:
            class_images[label].append((path, label))

    return [
        item
        for items in class_images.values()
        for item in items
    ]


train_samples = select_samples(train_dataset, 20)
val_samples = select_samples(val_dataset, 5)

print("Training images:", len(train_samples))
print("Validation images:", len(val_samples))


# Dataset for selected image paths
class SelectedImages(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        return image, label


transform = train_dataset.datasets[0].transform

train_data = SelectedImages(train_samples, transform)
val_data = SelectedImages(val_samples, transform)


# Load trained AlexNet
model = models.alexnet(weights=None)
model.classifier[6] = nn.Linear(4096, 100)

checkpoint = torch.load(
    r"D:\ImageNet_Project\Model\alexnet_balanced.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)

# Use AlexNet as feature extractor
model.classifier[6] = nn.Identity()
model = model.to(device)
model.eval()


def extract_features(dataset):
    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    features_list = []
    labels_list = []

    with torch.no_grad():
        for i, (images, labels) in enumerate(loader):
            images = images.to(device)
            features = model(images)

            features_list.append(features.cpu().numpy())
            labels_list.append(labels.numpy())

            if (i + 1) % 10 == 0:
                print("Processed batches:", i + 1)

    return (
        np.concatenate(features_list),
        np.concatenate(labels_list)
    )


print("Extracting training features...")
X_train, y_train = extract_features(train_data)

print("Extracting validation features...")
X_val, y_val = extract_features(val_data)


os.makedirs(r"D:\ImageNet_Project\Model", exist_ok=True)

np.savez_compressed(
    r"D:\ImageNet_Project\Model\alexnet_features.npz",
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val
)

print("Feature extraction completed!")
print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)
