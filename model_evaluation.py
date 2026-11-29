
import os
import torch
from tqdm import tqdm

from models.densenet121 import get_model
from data_pipeline.dataloader import create_dataloaders


# Evaluation configuration
BATCH_SIZE = 32
MODEL_PATH = "results/model.pth"


def evaluate():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Evaluation device: {device}")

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

    # Store true labels, predictions and probabilities
    true_labels = []
    predictions = []
    probabilities = []

    # Evaluation loop
    with torch.no_grad():

        for inputs, labels in tqdm(
            test_loader,
            desc="Evaluating",
            unit="batch"
        ):

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            # Get predicted classes
            _, predicted = torch.max(outputs, 1)

            # Calculate class probabilities
            probs = torch.nn.functional.softmax(outputs, dim=1)

            # Store evaluation results
            true_labels.extend(labels.cpu().numpy())
            predictions.extend(predicted.cpu().numpy())
            probabilities.extend(probs.cpu().numpy())

    print("\nModel evaluation pipeline completed successfully.")

    return true_labels, predictions, probabilities


if __name__ == "__main__":
    evaluate()