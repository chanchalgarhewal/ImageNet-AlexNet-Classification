accuracy = 47.48

with open(r"D:\ImageNet_Project\Results\validation_accuracy.txt", "w") as f:
    f.write(f"Validation Accuracy: {accuracy:.2f}%")

print("Validation accuracy saved successfully!")