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