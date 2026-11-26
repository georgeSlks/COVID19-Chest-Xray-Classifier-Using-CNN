import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from data_pipeline.datapreproc import train_transform, test_transform


# Dataset class for COVID and Normal images
class CustomCovidNormalDataset(Dataset):

    def __init__(self, normal_dir, covid_dir, transform=None):

        self.normal_images = [
            (os.path.join(normal_dir, image), 0)
            for image in os.listdir(normal_dir)
            if image.lower().endswith(".png")
        ]

        self.covid_images = [
            (os.path.join(covid_dir, image), 1)
            for image in os.listdir(covid_dir)
            if image.lower().endswith(".png")
        ]

        self.images = self.normal_images + self.covid_images
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image_path, label = self.images[index]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# Create train, validation and test DataLoaders
def create_dataloaders(batch_size=32):

    train_normal_dir = "dataset/processed/train/Normal"
    train_covid_dir = "dataset/processed/train/COVID"

    val_normal_dir = "dataset/processed/val/Normal"
    val_covid_dir = "dataset/processed/val/COVID"

    test_normal_dir = "dataset/processed/test/Normal"
    test_covid_dir = "dataset/processed/test/COVID"

    # Create datasets
    train_dataset = CustomCovidNormalDataset(
        train_normal_dir, train_covid_dir, transform=train_transform
    )

    val_dataset = CustomCovidNormalDataset(
        val_normal_dir, val_covid_dir, transform=test_transform
    )

    test_dataset = CustomCovidNormalDataset(
        test_normal_dir, test_covid_dir, transform=test_transform
    )

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False
    )

    return train_loader, val_loader, test_loader