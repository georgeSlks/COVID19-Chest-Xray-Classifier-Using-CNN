import torch.nn as nn
from torchvision import models


def get_model():

    # Load pretrained DenseNet121
    model = models.densenet121(
        weights=models.DenseNet121_Weights.DEFAULT
    )

    # Modify the classifier for binary classification
    model.classifier = nn.Linear(
        model.classifier.in_features,
        2
    )

    return model
