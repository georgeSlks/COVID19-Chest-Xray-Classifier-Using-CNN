import os
import torch
from tqdm import tqdm

from models.densenet121 import get_model
from data_pipeline.dataloader import create_dataloaders


# Testing configuration
BATCH_SIZE = 32
MODEL_PATH = "results/model.pth"


def test():

    # Select device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Testing device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Create DataLoaders
    _, _, test_loader = create_dataloaders(batch_size=BATCH_SIZE)

    # Initialize model
    model = get_model()

    # Load trained weights
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    # Move model to device
    model = model.to(device)

    # Set model to evaluation mode
    model.eval()

    # Evaluation metrics
    correct_predictions = 0
    total_samples = 0

    # Testing loop
    with torch.no_grad():

        for inputs, labels in tqdm(
            test_loader,
            desc="Testing",
            unit="batch"
        ):

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            _, predicted = torch.max(outputs, 1)

            correct_predictions += (
                predicted == labels
            ).sum().item()

            total_samples += labels.size(0)

    # Calculate test accuracy
    test_accuracy = (
        correct_predictions / total_samples
    ) * 100

    print(f"\nTest Accuracy: {test_accuracy:.2f}%")


if __name__ == "__main__":
    test()