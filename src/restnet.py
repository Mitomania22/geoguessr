import torchvision.models as models

# --- 1. Load the Pretrained ResNet18 ---
# weights=DEFAULT downloads the pre-trained ImageNet weights automatically
resnet18 = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# --- 2. Modify the Final Layer ---
# ResNet18 was originally built to classify 1000 ImageNet classes. 
# We need to change its final "fc" (fully connected) layer to output 5 classes.
num_ftrs = resnet18.fc.in_features # Get the number of input features (usually 512)
resnet18.fc = nn.Linear(num_ftrs, 5) # Replace the final layer

# Move to GPU
resnet18 = resnet18.to(device)

# --- 3. Setup Loss and Optimizer ---
criterion_resnet = nn.CrossEntropyLoss()
# We use a smaller learning rate for fine-tuning so we don't destroy the pretrained weights
optimizer_resnet = optim.Adam(resnet18.parameters(), lr=0.0001) 

print("ResNet18 initialized and ready to fine-tune!")

# --- 4. Training Loop for ResNet18 --- 
num_epochs = 10 # Pretrained models learn much faster, 10 epochs is usually enough

for epoch in range(num_epochs):
    resnet18.train() 
    running_loss = 0.0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer_resnet.zero_grad()
        outputs = resnet18(images)
        loss = criterion_resnet(outputs, labels)
        
        loss.backward()
        optimizer_resnet.step()
        
        running_loss += loss.item()
        
    avg_loss = running_loss / len(train_loader)
    
    # Evaluate on Validation Set
    resnet18.eval() 
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = resnet18(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    val_acc = accuracy_score(all_labels, all_preds)
    val_f1 = f1_score(all_labels, all_preds, average='macro')
    
    print(f"ResNet Epoch {epoch+1}/{num_epochs} | Train Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f}")

    # --- 1. Load Pretrained ResNet18 again ---
resnet_frozen = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# --- 2. FREEZE the backbone ---
# This tells PyTorch: "Do not calculate gradients for these layers. Do not update their weights."
for param in resnet_frozen.parameters():
    param.requires_grad = False

# --- 3. Replace the final layer ---
# The final layer is NOT frozen by default because we just created it.
num_ftrs = resnet_frozen.fc.in_features
resnet_frozen.fc = nn.Linear(num_ftrs, 5)

resnet_frozen = resnet_frozen.to(device)

# --- 4. Setup Loss and Optimizer ---
criterion_frozen = nn.CrossEntropyLoss()
# Because we are only training the final layer from scratch, we can use a slightly higher learning rate
optimizer_frozen = optim.Adam(resnet_frozen.fc.parameters(), lr=0.001) 

print("ResNet18 Frozen initialized and ready to train!")

# --- 5. Training Loop for Frozen ResNet ---
num_epochs = 10 

for epoch in range(num_epochs):
    resnet_frozen.train() 
    running_loss = 0.0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer_frozen.zero_grad()
        outputs = resnet_frozen(images)
        loss = criterion_frozen(outputs, labels)
        
        loss.backward()
        optimizer_frozen.step()
        
        running_loss += loss.item()
        
    avg_loss = running_loss / len(train_loader)
    
    # Evaluate on Validation Set
    resnet_frozen.eval() 
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = resnet_frozen(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    val_acc = accuracy_score(all_labels, all_preds)
    val_f1 = f1_score(all_labels, all_preds, average='macro')
    
    print(f"Frozen Epoch {epoch+1}/{num_epochs} | Train Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f}")

    # --- 1. Create a "No Augmentation" Transform ---
# We only resize and convert to tensor. No flipping, no color jittering.
no_augment_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# --- 2. Create a new Training DataLoader with NO augmentation ---
# (Keep val and test the same, they never had augmentation anyway)
train_loader_no_aug = DataLoader(
    CountryDataset("dataset_split/train", transform=no_augment_transform), 
    batch_size=16, shuffle=True, num_workers=0
)

# --- 3. Retrain Fine-Tuned ResNet18 WITHOUT Augmentation ---
resnet_no_aug = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
num_ftrs = resnet_no_aug.fc.in_features
resnet_no_aug.fc = nn.Linear(num_ftrs, 5)
resnet_no_aug = resnet_no_aug.to(device)

criterion_no_aug = nn.CrossEntropyLoss()
optimizer_no_aug = optim.Adam(resnet_no_aug.parameters(), lr=0.0001)

print("Training Fine-Tuned ResNet18 WITHOUT Data Augmentation...\n")

num_epochs = 10
for epoch in range(num_epochs):
    resnet_no_aug.train()
    running_loss = 0.0
    
    for images, labels in train_loader_no_aug:
        images, labels = images.to(device), labels.to(device)
        optimizer_no_aug.zero_grad()
        outputs = resnet_no_aug(images)
        loss = criterion_no_aug(outputs, labels)
        loss.backward()
        optimizer_no_aug.step()
        running_loss += loss.item()
        
    avg_loss = running_loss / len(train_loader_no_aug)
    
    resnet_no_aug.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = resnet_no_aug(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    val_f1 = f1_score(all_labels, all_preds, average='macro')
    print(f"No-Aug Epoch {epoch+1}/{num_epochs} | Loss: {avg_loss:.4f} | Val Macro-F1: {val_f1:.4f}")

    # --- PASTE THIS AT THE VERY TOP OF YOUR 3-SEED CELL ---
import torch
import torch.nn as nn
import torchvision.models as models
import torch.optim as optim
from sklearn.metrics import f1_score
import numpy as np
import random
from torch.utils.data import DataLoader
from torchvision import transforms
import os
from PIL import Image

# 1. Define device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 2. Quick re-setup of DataLoaders (Takes only 1-2 seconds)
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
])
val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

class CountryDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = sorted([d for d in os.listdir(root_dir) if not d.startswith('.')])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        self.samples = []
        for cls_name in self.classes:
            cls_dir = os.path.join(root_dir, cls_name)
            for img_name in os.listdir(cls_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(cls_dir, img_name), self.class_to_idx[cls_name]))
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform: image = self.transform(image)
        return image, label

# NOTE: Change "dataset_split" to "dataset" if your folder is named differently!
train_loader = DataLoader(CountryDataset("dataset_split/train", transform=train_transform), batch_size=16, shuffle=True)
val_loader = DataLoader(CountryDataset("dataset_split/val", transform=val_test_transform), batch_size=16, shuffle=False)
# ---------------------------------------------------------
# We will store the F1 scores from the 3 runs here
f1_scores = []

# Run the experiment 3 times
for run in range(1, 4):
    print(f"\n--- Starting Run {run}/3 ---")
    
    # 1. Set the random seeds for reproducibility
    # We multiply the run number to get 3 distinct seeds (42, 84, 126)
    seed = 42 * run 
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        
    # 2. Re-initialize the model from scratch for this run
    # (This ensures we don't carry over weights from the previous run)
    resnet_seed = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_ftrs = resnet_seed.fc.in_features
    resnet_seed.fc = nn.Linear(num_ftrs, 5)
    resnet_seed = resnet_seed.to(device)
    
    # 3. Setup Loss and Optimizer
    criterion_seed = nn.CrossEntropyLoss()
    optimizer_seed = optim.Adam(resnet_seed.parameters(), lr=0.0001)
    
    # 4. Train for 5 epochs (We use 5 instead of 10 to save time, as it's just for the seed test)
    resnet_seed.train()
    for epoch in range(5):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer_seed.zero_grad()
            outputs = resnet_seed(images)
            loss = criterion_seed(outputs, labels)
            loss.backward()
            optimizer_seed.step()
            
    # 5. Evaluate on Validation Set
    resnet_seed.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = resnet_seed(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    run_f1 = f1_score(all_labels, all_preds, average='macro')
    f1_scores.append(run_f1)
    print(f"Run {run} (Seed {seed}) Validation Macro-F1: {run_f1:.4f}")

# --- 6. Calculate Mean and Standard Deviation ---
mean_f1 = np.mean(f1_scores)
std_f1 = np.std(f1_scores)

print("\n" + "="*40)
print(f"3-SEED RULE RESULTS:")
print(f"Mean Macro-F1: {mean_f1:.4f}")
print(f"Standard Deviation: {std_f1:.4f}")
print("="*40)

import matplotlib.pyplot as plt
from PIL import Image

# 1. Find the indices of all misclassified images
# all_labels and all_preds were created in the previous cell
misclassified_indices = [i for i, (true, pred) in enumerate(zip(all_labels, all_preds)) if true != pred]

print(f"Total errors on Test Set: {len(misclassified_indices)} out of 150\n")

# 2. Get the file paths and labels for these errors
# test_dataset.samples contains the (path, label) pairs in the exact same order as the DataLoader
error_paths = [test_dataset.samples[i][0] for i in misclassified_indices]
error_true_labels = [test_dataset.samples[i][1] for i in misclassified_indices]
error_pred_labels = [all_preds[i] for i in misclassified_indices]

# 3. Plot the first 10 errors
fig, axes = plt.subplots(2, 5, figsize=(20, 8))
axes = axes.flatten()

for i in range(10):
    if i < len(error_paths):
        img = Image.open(error_paths[i])
        axes[i].imshow(img)
        
        true_name = train_dataset.classes[error_true_labels[i]]
        pred_name = train_dataset.classes[error_pred_labels[i]]
        
        axes[i].set_title(f"True: {true_name}\nPred: {pred_name}", color='red', fontsize=12, fontweight='bold')
        axes[i].axis('off')

plt.suptitle("10 Misclassified Images from the Test Set", fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()