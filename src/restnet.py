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