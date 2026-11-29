import os
import torch
import numpy as np
from tqdm import tqdm

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score


from models.densenet121 import get_model
from data_pipeline.dataloader import create_dataloaders


# Evaluation configuration
BATCH_SIZE = 32
MODEL_PATH = "results/model.pth"


def evaluate():

    # Select device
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


def calculate_metrics(true_labels, predictions, probabilities):

    # Calculate accuracy
    accuracy = accuracy_score(true_labels, predictions)

    # Generate classification report
    report = classification_report(
        true_labels,
        predictions,
        labels=[0, 1],
        target_names=["Normal", "COVID"],
        zero_division=0
    )

    # Calculate ROC-AUC
    probabilities = np.array(probabilities)

    auc = roc_auc_score(
        true_labels,
        probabilities[:, 1]
    )

    # Calculate confusion matrix
    matrix = confusion_matrix(
        true_labels,
        predictions,
        labels=[0, 1]
    )

    # Display evaluation results
    print("\n========== MODEL EVALUATION ==========")

    print(f"\nAccuracy: {accuracy:.4f}")

    print("\nClassification Report:")
    print(report)

    print(f"ROC-AUC: {auc:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("======================================")


if __name__ == "__main__":

    true_labels, predictions, probabilities = evaluate()

    calculate_metrics(
        true_labels,
        predictions,
        probabilities
    )