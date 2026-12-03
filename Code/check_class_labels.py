from balanced_training import balanced_indices
from load_dataset import train_datasets

for class_id in range(10):
    index = balanced_indices[class_id * 50]

    for dataset in train_datasets:
        if index < len(dataset.samples):
            path, label = dataset.samples[index]
            break
        index -= len(dataset.samples)

    print("Class ID:", label)
    print("Image:", path)
    print("----------------")