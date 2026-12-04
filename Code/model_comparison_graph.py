
import matplotlib.pyplot as plt

# Model accuracy results
models = ["AlexNet", "Decision Tree"]
accuracy = [47.80, 9.60]

# Create bar graph
plt.figure(figsize=(8, 5))

bars = plt.bar(models, accuracy)

plt.title("AlexNet vs Decision Tree Accuracy")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

# Show accuracy values above bars
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.2f}%",
        ha="center"
    )

plt.tight_layout()

# Save graph
plt.savefig(
    r"D:\ImageNet_Project\Results\model_comparison.png"
)

plt.show()

print("Comparison graph saved successfully!")
