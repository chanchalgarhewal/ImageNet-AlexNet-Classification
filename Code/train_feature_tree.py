
import numpy as np
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load AlexNet extracted features
data = np.load(r"D:\ImageNet_Project\Model\alexnet_features.npz")

X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]

print("Training feature shape:", X_train.shape)
print("Validation feature shape:", X_val.shape)

# Train Decision Tree
model = DecisionTreeClassifier(
    max_depth=20,
    random_state=42
)

model.fit(X_train, y_train)
print("Decision Tree training completed!")

# Evaluate model
predictions = model.predict(X_val)
accuracy = accuracy_score(y_val, predictions)

print(f"Decision Tree Accuracy: {accuracy * 100:.2f}%")

# Save trained model
joblib.dump(
    model,
    r"D:\ImageNet_Project\Model\decision_tree_alexnet_features.pkl"
)

# Save accuracy
with open(r"D:\ImageNet_Project\Results\decision_tree_feature_accuracy.txt", "w") as f:
    f.write(f"{accuracy * 100:.2f}%")

print("Feature-based Decision Tree and accuracy saved!")
