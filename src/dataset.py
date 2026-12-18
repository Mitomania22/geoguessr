import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# --- 1. The Dataset Class ---
class CountryDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        root_dir: Path to the folder containing the class subfolders (e.g., 'dataset/train')
        transform: The torchvision transforms to apply to the images
        """
        self.root_dir = root_dir
        self.transform = transform
        
        # Get the names of the subfolders (our 5 classes: us, uk, russia, japan, netherlands)
        # sorted() ensures the order is always the same, which is crucial for reproducibility
        self.classes = sorted(os.listdir(root_dir))
        
        # Create a dictionary mapping class names to integers (e.g., 'japan': 0, 'uk': 1)
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        # Build a list of all image paths and their corresponding integer labels
        self.samples = []
        for cls_name in self.classes:
            cls_dir = os.path.join(root_dir, cls_name)
            for img_name in os.listdir(cls_dir):
                # Only load actual image files, ignore hidden files like .DS_Store
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(cls_dir, img_name)
                    label = self.class_to_idx[cls_name]
                    self.samples.append((img_path, label))

    def __len__(self):
        # Returns the total number of images in this dataset
        return len(self.samples)

    def __getitem__(self, idx):
        # This method is called by the DataLoader to get one specific image
        img_path, label = self.samples[idx]
        
        # Open the image and force it to have 3 color channels (RGB)
        # Some screenshots might be grayscale or have an alpha channel; this fixes that.
        image = Image.open(img_path).convert("RGB")
        
        # Apply the transforms (resize, augmentation, convert to tensor)
        if self.transform:
            image = self.transform(image)
            
        return image, label


# --- 2. The Transforms (Regularization Test) ---
# Syllabus requirement: "Test one regularization choice: data augmentation... with and without."
# We apply augmentation ONLY to the training set.

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),             # ResNet/MobileNet expect 224x224
    transforms.RandomHorizontalFlip(p=0.5),    # Augmentation: flip image horizontally
    transforms.ColorJitter(brightness=0.2, contrast=0.2), # Augmentation: change lighting
    transforms.ToTensor(),                     # Converts PIL image to PyTorch tensor (0-1 range)
])

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),             # Same size for fair comparison
    transforms.ToTensor(),                     # NO augmentation for validation/test!
])


# --- 3. The DataLoaders ---
# NOTE: Change these paths if your folders are named differently on your computer!
train_dataset = CountryDataset("dataset/train", transform=train_transform)
val_dataset = CountryDataset("dataset/val", transform=val_test_transform)
test_dataset = CountryDataset("dataset/test", transform=val_test_transform)

# Syllabus requirement: "Make everything reproducible: seed..."
# We set a fixed random seed for the DataLoader shuffling
torch.manual_seed(42)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)


# --- 4. Sanity Check (Run this to prove it works) ---
if __name__ == "__main__":
    print(f"Classes found: {train_dataset.classes}")
    print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}, Test size: {len(test_dataset)}")
    
    # Grab one batch from the training loader
    images, labels = next(iter(train_loader))
    print(f"Batch image shape: {images.shape}")  # Should be [32, 3, 224, 224]
    print(f"Batch labels shape: {labels.shape}") # Should be [32]