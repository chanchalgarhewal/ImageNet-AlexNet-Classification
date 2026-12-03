losses = [2.7291, 1.6034, 1.1508]

with open(r"D:\ImageNet_Project\Results\training_loss.txt", "w") as f:
    for epoch, loss in enumerate(losses, 1):
        f.write(f"Epoch {epoch}: {loss}\n")

print("Updated training losses saved!")