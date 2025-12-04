"""
AI vs Human Image Detector - CIFAKE Dataset
Based on: "AI or Human Detector (Text, Image, Video)" - IJRPR 2025

This script implements an image-only CNN classifier for detecting AI-generated vs Real images.
Dataset: CIFAKE (120K images, 32x32 RGB)
- REAL: CIFAR-10 images
- FAKE: Stable Diffusion generated images

Architecture follows research paper principles:
- Explainable AI with confidence scores
- Multi-modal foundation (extendable to text/video)
- Transparent classification results
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from PIL import Image
import json
from datetime import datetime

# ============================================================================
# CONFIGURATION
# ============================================================================

# **CHANGE THIS TO YOUR LOCAL DATASET PATH**
DATASET_PATH = "./archive"  # Should contain train/ and test/ folders

# Training hyperparameters
BATCH_SIZE = 64
NUM_EPOCHS = 20
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2  # 20% of training data for validation

# Model save path
MODEL_SAVE_PATH = "cifake_cnn.pth"
BEST_MODEL_PATH = "cifake_best_model.pth"

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# ============================================================================
# DATA PREPARATION
# ============================================================================

def prepare_data():
    """
    Load CIFAKE dataset using ImageFolder.
    Apply data augmentation for training, normalization for all.
    
    Returns:
        train_loader, val_loader, test_loader
    """
    # Data transforms following best practices for 32x32 images
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),  # Data augmentation
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],  # ImageNet stats
                           std=[0.229, 0.224, 0.225])
    ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Load datasets
    # ImageFolder expects: dataset_path/class_name/image.jpg
    # Our structure: archive/train/FAKE/, archive/train/REAL/
    train_dataset = datasets.ImageFolder(
        root=os.path.join(DATASET_PATH, "train"),
        transform=train_transform
    )
    
    test_dataset = datasets.ImageFolder(
        root=os.path.join(DATASET_PATH, "test"),
        transform=test_transform
    )
    
    # Split training into train/validation
    train_size = int((1 - VALIDATION_SPLIT) * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_subset, val_subset = random_split(
        train_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Create data loaders
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, 
                            shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, 
                          shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, 
                           shuffle=False, num_workers=2, pin_memory=True)
    
    print(f"Dataset loaded successfully!")
    print(f"  Training samples: {len(train_subset)}")
    print(f"  Validation samples: {len(val_subset)}")
    print(f"  Test samples: {len(test_dataset)}")
    print(f"  Classes: {train_dataset.classes}")  # Should be ['FAKE', 'REAL']
    print(f"  Class to index mapping: {train_dataset.class_to_idx}")
    
    return train_loader, val_loader, test_loader, train_dataset.class_to_idx


# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

class CIFAKEDetector(nn.Module):
    """
    Custom CNN architecture for 32x32 image classification.
    
    Architecture:
    - 3 Convolutional blocks with BatchNorm and MaxPool
    - 2 Fully connected layers with Dropout
    - Binary classification output (FAKE vs REAL)
    """
    def __init__(self):
        super(CIFAKEDetector, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 32x32 -> 16x16
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 16x16 -> 8x8
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 8x8 -> 4x4
        )
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2)  # Binary classification: FAKE (0) or REAL (1)
        )
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.fc(x)
        return x


def create_resnet_model():
    """
    Alternative: Use ResNet18 with modified first layer for 32x32 images.
    Transfer learning approach.
    """
    model = models.resnet18(pretrained=True)
    
    # Modify first conv layer for 32x32 input (default expects 224x224)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()  # Remove maxpool to preserve resolution
    
    # Modify final layer for binary classification
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 2)
    
    return model


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / total
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    val_loss = running_loss / total
    val_acc = 100 * correct / total
    return val_loss, val_acc


def train_model(model, train_loader, val_loader, num_epochs=NUM_EPOCHS):
    """
    Complete training pipeline with validation and best model saving.
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                      factor=0.5, patience=3)
    
    # Track metrics
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    best_val_acc = 0.0
    
    print("\n" + "="*70)
    print("TRAINING STARTED")
    print("="*70)
    
    for epoch in range(num_epochs):
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, 
                                           optimizer, DEVICE)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Print progress
        print(f"Epoch [{epoch+1}/{num_epochs}]")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
        print("-" * 70)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
            }, BEST_MODEL_PATH)
            print(f"  ✓ Best model saved! (Val Acc: {val_acc:.2f}%)")
    
    print("="*70)
    print(f"TRAINING COMPLETED - Best Val Acc: {best_val_acc:.2f}%")
    print("="*70 + "\n")
    
    return history


def evaluate_test(model, test_loader, class_to_idx):
    """
    Evaluate model on test set with detailed metrics.
    """
    model.eval()
    correct = 0
    total = 0
    class_correct = [0, 0]
    class_total = [0, 0]
    
    print("\n" + "="*70)
    print("TEST SET EVALUATION")
    print("="*70)
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Per-class accuracy
            for i in range(len(labels)):
                label = labels[i]
                class_correct[label] += (predicted[i] == label).item()
                class_total[label] += 1
    
    # Overall accuracy
    overall_acc = 100 * correct / total
    print(f"\nOverall Test Accuracy: {overall_acc:.2f}%")
    print(f"Correct: {correct}/{total}")
    
    # Per-class accuracy
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    print("\nPer-Class Accuracy:")
    for i in range(2):
        class_name = idx_to_class[i]
        class_acc = 100 * class_correct[i] / class_total[i] if class_total[i] > 0 else 0
        print(f"  {class_name}: {class_acc:.2f}% ({class_correct[i]}/{class_total[i]})")
    
    print("="*70 + "\n")
    
    return overall_acc


def plot_training_history(history):
    """
    Plot training and validation metrics.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    ax1.plot(history['train_loss'], label='Train Loss', marker='o')
    ax1.plot(history['val_loss'], label='Val Loss', marker='s')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax2.plot(history['train_acc'], label='Train Acc', marker='o')
    ax2.plot(history['val_acc'], label='Val Acc', marker='s')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150)
    print("Training history plot saved as 'training_history.png'")
    plt.close()


# ============================================================================
# INFERENCE FUNCTION (EXPLAINABLE AI)
# ============================================================================

def predict_image(image_path, model, class_to_idx, device=DEVICE):
    """
    Predict whether an image is FAKE or REAL with confidence score.
    
    Following research paper principles:
    - Explainable AI with confidence scores
    - Transparent classification
    
    Args:
        image_path: Path to image file
        model: Trained PyTorch model
        class_to_idx: Class mapping dictionary
        device: torch device
    
    Returns:
        dict: {
            "class": "FAKE" or "REAL",
            "confidence": float between 0 and 1,
            "probabilities": {"FAKE": float, "REAL": float},
            "raw_scores": [score_fake, score_real]
        }
    """
    # Prepare image
    transform = transforms.Compose([
        transforms.Resize((32, 32)),  # Ensure 32x32
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    try:
        image = Image.open(image_path).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Inference
        model.eval()
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            predicted_class = predicted.item()
            confidence_score = confidence.item()
        
        # Map to class names
        idx_to_class = {v: k for k, v in class_to_idx.items()}
        class_name = idx_to_class[predicted_class]
        
        # Prepare result with explainable AI format
        result = {
            "class": class_name,
            "confidence": round(confidence_score, 4),
            "probabilities": {
                "FAKE": round(probabilities[0][0].item(), 4),
                "REAL": round(probabilities[0][1].item(), 4)
            },
            "raw_scores": [
                round(outputs[0][0].item(), 4),
                round(outputs[0][1].item(), 4)
            ],
            "image_path": image_path,
            "timestamp": datetime.now().isoformat()
        }
        
        return result
        
    except Exception as e:
        return {
            "error": str(e),
            "class": None,
            "confidence": 0.0
        }


def predict_and_display(image_path, model, class_to_idx):
    """
    Predict and display result with visualization.
    """
    result = predict_image(image_path, model, class_to_idx)
    
    print("\n" + "="*70)
    print("PREDICTION RESULT (Explainable AI)")
    print("="*70)
    print(f"Image: {image_path}")
    print(f"Predicted Class: {result['class']}")
    print(f"Confidence: {result['confidence']*100:.2f}%")
    print(f"\nProbability Distribution:")
    print(f"  FAKE: {result['probabilities']['FAKE']*100:.2f}%")
    print(f"  REAL: {result['probabilities']['REAL']*100:.2f}%")
    print("="*70 + "\n")
    
    return result


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Main execution pipeline:
    1. Load data
    2. Create model
    3. Train model
    4. Evaluate on test set
    5. Save model
    6. Demo inference
    """
    
    print("\n" + "="*70)
    print("AI vs HUMAN IMAGE DETECTOR - CIFAKE DATASET")
    print("Based on: IJRPR 2025 Research Paper")
    print("="*70 + "\n")
    
    # Step 1: Prepare data
    print("STEP 1: Loading Dataset...")
    train_loader, val_loader, test_loader, class_to_idx = prepare_data()
    
    # Step 2: Create model
    print("\nSTEP 2: Creating Model...")
    print("Choose architecture:")
    print("  1. Custom CNN (lightweight, fast)")
    print("  2. ResNet18 (transfer learning, higher accuracy)")
    
    model_choice = input("Enter choice (1 or 2, default=1): ").strip() or "1"
    
    if model_choice == "2":
        print("Creating ResNet18 model...")
        model = create_resnet_model()
    else:
        print("Creating Custom CNN model...")
        model = CIFAKEDetector()
    
    model = model.to(DEVICE)
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Step 3: Train model
    print("\nSTEP 3: Training Model...")
    proceed = input("Start training? (y/n, default=y): ").strip().lower() or "y"
    
    if proceed == "y":
        history = train_model(model, train_loader, val_loader, NUM_EPOCHS)
        plot_training_history(history)
        
        # Load best model for evaluation
        checkpoint = torch.load(BEST_MODEL_PATH)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded best model from epoch {checkpoint['epoch']+1}")
    else:
        print("Skipping training. Loading existing model...")
        checkpoint = torch.load(BEST_MODEL_PATH)
        model.load_state_dict(checkpoint['model_state_dict'])
    
    # Step 4: Evaluate on test set
    print("\nSTEP 4: Evaluating on Test Set...")
    test_acc = evaluate_test(model, test_loader, class_to_idx)
    
    # Step 5: Save final model
    print("\nSTEP 5: Saving Model...")
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_to_idx': class_to_idx,
        'test_accuracy': test_acc,
        'architecture': 'ResNet18' if model_choice == "2" else 'CustomCNN'
    }, MODEL_SAVE_PATH)
    print(f"Model saved as '{MODEL_SAVE_PATH}'")
    
    # Step 6: Demo inference
    print("\nSTEP 6: Demo Inference (Explainable AI)")
    print("Testing prediction function on sample images...")
    
    # Test on a few images from test set
    test_dir = os.path.join(DATASET_PATH, "test")
    sample_fake = os.path.join(test_dir, "FAKE", os.listdir(os.path.join(test_dir, "FAKE"))[0])
    sample_real = os.path.join(test_dir, "REAL", os.listdir(os.path.join(test_dir, "REAL"))[0])
    
    print("\nTesting on FAKE image:")
    predict_and_display(sample_fake, model, class_to_idx)
    
    print("Testing on REAL image:")
    predict_and_display(sample_real, model, class_to_idx)
    
    print("\n" + "="*70)
    print("ALL STEPS COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\nNext steps:")
    print("  1. Use predict_image(path) function for inference")
    print("  2. Load model: torch.load('cifake_cnn.pth')")
    print("  3. Integrate into web application")
    print("  4. Extend to multi-modal (text, video) as per research paper")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()