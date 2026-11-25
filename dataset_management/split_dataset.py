
import os
import shutil
from sklearn.model_selection import train_test_split


# Dataset directories
RAW_DIR = "dataset/raw"
PROCESSED_DIR = "dataset/processed"

# Dataset configuration
CLASSES = ["COVID", "Normal"]

TRAIN_SIZE = 0.8
VAL_SIZE = 0.1
TEST_SIZE = 0.1

RANDOM_STATE = 42

#Create the train, validation and test directories.
def create_directories():

    for split in ["train", "val", "test"]:
        for class_name in CLASSES:
            directory = os.path.join(PROCESSED_DIR, split, class_name)
            os.makedirs(directory, exist_ok=True)


#Return all PNG images from a directory.
def get_images(directory):

    images = []

    for filename in os.listdir(directory):
        if filename.lower().endswith(".png"):
            images.append(filename)

    return images

#Prevent splitting if processed directories already contain images.
def check_processed_directories():
    for split in ["train", "val", "test"]:
        for class_name in CLASSES:
            directory = os.path.join(PROCESSED_DIR, split, class_name)

            if not os.path.isdir(directory):
                continue

            if get_images(directory):
                raise FileExistsError(
                    f"Processed directory is not empty: {directory}"
                )


#Split and copy images belonging to one class.
def split_class_dataset(class_name):
    source_dir = os.path.join(RAW_DIR, class_name)

    if class_name == "COVID":
        source_dir = os.path.join(source_dir, "images")

    images = get_images(source_dir)

    # Split into training and temporary sets
    train_images, temp_images = train_test_split(
        images,
        test_size=1 - TRAIN_SIZE,
        random_state=RANDOM_STATE
    )

    # Split temporary set into validation and test
    val_ratio = VAL_SIZE / (VAL_SIZE + TEST_SIZE)

    val_images, test_images = train_test_split(
        temp_images,
        train_size=val_ratio,
        random_state=RANDOM_STATE
    )

    # Define destination directories
    splits = {
        "train": train_images,
        "val": val_images,
        "test": test_images
    }

    for split, split_images in splits.items():

        target_dir = os.path.join(PROCESSED_DIR, split, class_name)

        for image in split_images:
            source_path = os.path.join(source_dir, image)
            target_path = os.path.join(target_dir, image)

            shutil.copy2(source_path, target_path)

        print(f"{class_name} - {split}: {len(split_images)} images")


#Run the complete dataset split
def main():

    check_processed_directories()
    create_directories()

    for class_name in CLASSES:
        split_class_dataset(class_name)

    print("\nDataset splitting completed successfully.")


if __name__ == "__main__":
    main()