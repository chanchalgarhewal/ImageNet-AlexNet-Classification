import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, ConcatDataset

base_path = r"D:\ImageNet_Project\Dataset"

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_folders = ["train.X1", "train.X2", "train.X3", "train.X4"]

# Find all 100 classes
all_classes = set()

for folder in train_folders + ["val.X"]:
    path = os.path.join(base_path, folder)

    for name in os.listdir(path):
        if os.path.isdir(os.path.join(path, name)):
            all_classes.add(name)

all_classes = sorted(all_classes)

# Create one common label mapping
class_to_idx = {
    name: index for index, name in enumerate(all_classes)
}

# Load dataset and correct its labels
def load_and_fix_labels(path):
    dataset = datasets.ImageFolder(path, transform=transform)

    fixed_samples = []

    for image_path, old_label in dataset.samples:
        class_name = dataset.classes[old_label]
        new_label = class_to_idx[class_name]
        fixed_samples.append((image_path, new_label))

    dataset.samples = fixed_samples
    dataset.imgs = fixed_samples
    dataset.targets = [label for _, label in fixed_samples]

    return dataset

# Load training datasets
train_datasets = []

for folder in train_folders:
    path = os.path.join(base_path, folder)
    dataset = load_and_fix_labels(path)
    train_datasets.append(dataset)

train_dataset = ConcatDataset(train_datasets)

# Load validation dataset
val_dataset = load_and_fix_labels(
    os.path.join(base_path, "val.X")
)

# Create DataLoaders
train_loader = DataLoader(
    train_dataset, batch_size=32, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=32, shuffle=False
)

print("Total classes:", len(class_to_idx))
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("First 10 class mappings:")
for name, index in list(class_to_idx.items())[:10]:
    print(name, "=", index)