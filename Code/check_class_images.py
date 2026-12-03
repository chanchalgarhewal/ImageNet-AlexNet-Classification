from balanced_training import balanced_dataset
from collections import defaultdict
import matplotlib.pyplot as plt
import torch

class_images = defaultdict(list)

for image, label in balanced_dataset:
    if len(class_images[label]) < 3:
        class_images[label].append(image)

fig, axes = plt.subplots(3, 3, figsize=(8, 8))

for i, ax in enumerate(axes.flat):
    image = class_images[i][0]

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    image = image * std + mean
    image = image.permute(1, 2, 0).clamp(0, 1).numpy()

    ax.imshow(image)
    ax.set_title(f"Class {i}")
    ax.axis("off")

plt.tight_layout()
plt.show()