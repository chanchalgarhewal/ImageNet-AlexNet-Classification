from load_dataset import train_datasets, class_to_idx
from collections import Counter

all_samples = []

for dataset in train_datasets:
    all_samples.extend(dataset.samples)

subset = all_samples[:5000]

counts = Counter(label for _, label in subset)

print("Total classes in 5000 images:", len(counts))
print("Images per class:")

for label, count in sorted(counts.items()):
    print(label, count)