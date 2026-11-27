import os
import torch
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm

from models.densenet121 import get_model
from data_pipeline.dataloader import create_dataloaders
from loss_function import get_loss_function


# Training configuration
BATCH_SIZE = 64
LEARNING_RATE = 0.0001
NUM_EPOCHS = 10

MODEL_SAVE_PATH = "results/model.pth"
PLOTS_SAVE_DIR = "results/plots"


def train():

    # Select device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")

    # Create DataLoaders
    train_loader, _, _ = create_dataloaders(batch_size=BATCH_SIZE)

    # Initialize model
    model = get_model()
    model = model.to(device)

    # Define loss function and optimizer
    criterion = get_loss_function()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Metrics tracking
    train_loss = []
    train_acc = []

    # Training loop
    for epoch in range(NUM_EPOCHS):

        model.train()

        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0

        for inputs, labels in tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}",
            unit="batch"
        ):

            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            # Calculate accuracy
            _, predicted = torch.max(outputs, 1)

            correct_predictions += (predicted == labels).sum().item()
            total_samples += labels.size(0)

            running_loss += loss.item()

        # Calculate epoch metrics
        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = correct_predictions / total_samples * 100

        train_loss.append(epoch_loss)
        train_acc.append(epoch_accuracy)

        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}], "
            f"Loss: {epoch_loss:.4f}, "
            f"Accuracy: {epoch_accuracy:.2f}%"
        )

    # Create results directories
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    os.makedirs(PLOTS_SAVE_DIR, exist_ok=True)

    # Save model weights
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"\nModel saved successfully: {MODEL_SAVE_PATH}")

    # Plot training metrics
    plt.figure(figsize=(12, 5))

    # Training loss
    plt.subplot(1, 2, 1)
    plt.plot(range(1, NUM_EPOCHS + 1), train_loss, label="Train Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()

    # Training accuracy
    plt.subplot(1, 2, 2)
    plt.plot(range(1, NUM_EPOCHS + 1), train_acc, label="Train Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy (%)")
    plt.legend()

    plt.tight_layout()

    # Save plots
    plots_path = os.path.join(PLOTS_SAVE_DIR, "training_metrics.png")
    plt.savefig(plots_path, dpi=300, bbox_inches="tight")

    print(f"Training plots saved successfully: {plots_path}")

    # Display plots
    plt.show()

    plt.close()


if __name__ == "__main__":
    train()