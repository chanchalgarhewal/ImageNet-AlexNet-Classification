import matplotlib.pyplot as plt

epochs = [1, 2, 3]
losses = [2.7291, 1.6034, 1.1508]

plt.figure(figsize=(8, 5))

plt.plot(epochs, losses, marker="o")

plt.title("AlexNet Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.xticks(epochs)
plt.grid(True)

plt.savefig(
    r"D:\ImageNet_Project\Results\results_graph.png"
)

plt.show()

print("Training loss graph saved successfully!")