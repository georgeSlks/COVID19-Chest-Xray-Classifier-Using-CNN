import torch.nn as nn

def get_loss_function():

    criterion = nn.CrossEntropyLoss()
    
    return criterion