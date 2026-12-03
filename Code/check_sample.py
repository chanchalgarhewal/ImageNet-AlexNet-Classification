
from balanced_training import balanced_dataset
from collections import Counter

labels = [label for _, label in balanced_dataset]
counts = Counter(labels)

print("Total classes:", len(counts))
print("Minimum images per class:", min(counts.values()))
print("Maximum images per class:", max(counts.values()))

image, label = balanced_dataset[0]

print("Image shape:", image.shape)
print("Label:", label)
print("Pixel minimum:", image.min().item())
print("Pixel maximum:", image.max().item())