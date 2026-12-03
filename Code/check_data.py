from load_dataset import train_loader

# Get one batch
images, labels = next(iter(train_loader))

print("Image batch shape:", images.shape)
print("Labels shape:", labels.shape)

print("First 10 labels:", labels[:10].tolist())