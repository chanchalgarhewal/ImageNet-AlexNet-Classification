
import os
import numpy as np
import joblib

from PIL import Image
from collections import defaultdict
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

from load_dataset import train_dataset, val_dataset

# Images ko numerical features mein convert karna
def prepare_data(dataset, images_per_class):
    class_images = defaultdict(list)

    # Training ya validation images collect karna
    if hasattr(dataset, "datasets"):
        samples = []
        for part in dataset.datasets:
            samples.extend(part.samples)
    else:
        samples = dataset.samples

    for image_path, label in samples:
        if len(class_images[label]) < images_per_class:
            class_images[label].append((image_path, label))

    X = []
    y = []

    for items in class_images.values():
        for image_path, label in items:
            image = Image.open(image_path).convert("L")
            image = image.resize((32, 32))

            X.append(np.array(image).flatten())
            y.append(label)

    return np.array(X), np.array(y)


# Prepare training and validation data
X_train, y_train = prepare_data(train_dataset, 20)
X_val, y_val = prepare_data(val_dataset, 5)

print("Training images:", len(X_train))
print("Validation images:", len(X_val))

# Create Decision Tree
model = DecisionTreeClassifier(
    max_depth=20,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

print("Decision Tree training completed!")

# Evaluate model
predictions = model.predict(X_val)
accuracy = accuracy_score(y_val, predictions)

print(f"Decision Tree Accuracy: {accuracy * 100:.2f}%")

# Save model
joblib.dump(
    model,
    r"D:\ImageNet_Project\Model\decision_tree.pkl"
)

# Save accuracy
with open(
    r"D:\ImageNet_Project\Results\decision_tree_accuracy.txt", "w"
) as f:
    f.write(str(accuracy * 100))

print("Decision Tree model and accuracy saved!")
