
import os
from load_dataset import train_datasets, val_dataset, class_to_idx

print("Total classes:", len(class_to_idx))

def check_dataset(datasets):
    errors = []

    for dataset in datasets:
        for image_path, label in dataset.samples:
            class_name = os.path.basename(
                os.path.dirname(image_path)
            )

            expected_label = class_to_idx.get(class_name)

            if expected_label is None or label != expected_label:
                errors.append((image_path, label, expected_label))

    return errors

# Check training and validation labels
train_errors = check_dataset(train_datasets)
val_errors = check_dataset([val_dataset])

print("Training label errors:", len(train_errors))
print("Validation label errors:", len(val_errors))

if len(train_errors) == 0 and len(val_errors) == 0:
    print("All dataset labels are correctly mapped!")
else:
    print("Some labels need correction.")
    print("Training examples:", train_errors[:5])
    print("Validation examples:", val_errors[:5])
