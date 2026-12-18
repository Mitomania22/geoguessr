import torch
import torch.nn as nn
import torch.optim as optim

# --- 1. Define the Baseline CNN Architecture ---
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=5):
        super(SimpleCNN, self).__init__()
        
        # Feature Extractor (Convolutional Layers)
        # We use Conv2d -> ReLU -> MaxPool to find patterns and shrink the image
        self.features = nn.Sequential(
            # Block 1: 224x224 -> 112x112
            nn.Conv2d(3, 16, kernel_size=3, padding=1), # 3 input channels (RGB), 16 filters
            nn.ReLU(),
            nn.MaxPool2d(2), 
            
            # Block 2: 112x112 -> 56x56
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2), 
            
            # Block 3: 56x56 -> 28x28
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)  
        )
        
        # Classifier (Fully Connected Layers)
        # After 3 MaxPools, a 224x224 image becomes 28x28. 
        # 64 channels * 28 * 28 = 50,176 features.
        self.classifier = nn.Sequential(
            nn.Linear(64 * 28 * 28, 128),
            nn.ReLU(),
            nn.Dropout(0.5), # Regularization to prevent overfitting
            nn.Linear(128, num_classes) # 5 outputs for your 5 countries
        )

    def forward(self, x):
        x = self.features(x)
        # CRITICAL: Flatten the 4D tensor (batch, channels, height, width) into 2D
        x = x.view(x.size(0), -1) 
        x = self.classifier(x)
        return x

# --- 2. Setup Training Environment ---
# Check for GPU (Crucial for Colab/Kaggle)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Initialize the model, loss function, and optimizer
model = SimpleCNN(num_classes=5).to(device)
criterion = nn.CrossEntropyLoss() # Standard for multi-class classification
optimizer = optim.Adam(model.parameters(), lr=0.001) # Adaptive learning rate

print("Baseline CNN initialized successfully!")

from sklearn.metrics import f1_score, accuracy_score
import time

num_epochs = 15 # Start with 15 epochs to see how it learns

for epoch in range(num_epochs):
    model.train() # Puts model in training mode (enables Dropout)
    running_loss = 0.0
    
    for images, labels in train_loader:
        # 1. Move data to GPU
        images, labels = images.to(device), labels.to(device)
        
        # 2. Zero the gradients (otherwise they accumulate and explode)
        optimizer.zero_grad()
        
        # 3. Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # 4. Backward pass and optimize
        loss.backward() # Calculates gradients
        optimizer.step() # Updates weights
        
        running_loss += loss.item()
        
    # Print training loss
    avg_loss = running_loss / len(train_loader)
    
    # --- Evaluate on Validation Set ---
    model.eval() # Puts model in eval mode (disables Dropout)
    all_preds = []
    all_labels = []
    
    with torch.no_grad(): # Disables gradient calculation to save memory
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            
            # Get the class with the highest probability
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    # Calculate metrics
    val_acc = accuracy_score(all_labels, all_preds)
    val_f1 = f1_score(all_labels, all_preds, average='macro')
    
    print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f}")