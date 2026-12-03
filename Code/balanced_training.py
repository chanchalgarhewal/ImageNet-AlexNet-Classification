import random
from collections import defaultdict
from torch.utils.data import Subset
from load_dataset import train_dataset, train_datasets

random.seed(42)

class_indices = defaultdict(list)

offset = 0

for dataset in train_datasets:
    for local_index, (_, label) in enumerate(dataset.samples):
        class_indices[label].append(offset + local_index)

    offset += len(dataset)

balanced_indices = []

for label in sorted(class_indices):
    selected = random.sample(class_indices[label], 50)
    balanced_indices.extend(selected)

balanced_dataset = Subset(train_dataset, balanced_indices)
print("First 10 balanced indices:", balanced_indices[:10])

print("Total balanced images:", len(balanced_dataset))
print("Total classes:", len(class_indices))