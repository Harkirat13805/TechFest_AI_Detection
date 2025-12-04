"""
Simple Inference Script for CIFAKE Detector
Usage: python simple_inference.py <image_path>
"""

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import sys
import os

# ============================================================================
# MODEL ARCHITECTURE (must match training)
# ============================================================================

class CIFAKEDetector(nn.Module):
    """Custom CNN for CIFAKE classification"""
    def __init__(self):
        super(CIFAKEDetector, self).__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2)
        )
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.fc(x)
        return x


# ============================================================================
# INFERENCE FUNCTION
# ============================================================================

def predict_image(image_path, model_path='cifake_cnn.pth', device='cpu'):
    """
    Predict if an image is FAKE or REAL.
    
    Args:
        image_path: Path to image file
        model_path: Path to saved model
        device: 'cpu' or 'cuda'
    
    Returns:
        dict with prediction results
    """
    # Load model
    checkpoint = torch.load(model_path, map_location=device)
    model = CIFAKEDetector()
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    model.to(device)
    
    class_to_idx = checkpoint['class_to_idx']
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    
    # Prepare image
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    try:
        image = Image.open(image_path).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Inference
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            predicted_class = predicted.item()
            confidence_score = confidence.item()
        
        # Prepare result
        class_name = idx_to_class[predicted_class]
        
        result = {
            "success": True,
            "image_path": image_path,
            "prediction": class_name,
            "confidence": round(confidence_score * 100, 2),
            "probabilities": {
                "FAKE": round(probabilities[0][0].item() * 100, 2),
                "REAL": round(probabilities[0][1].item() * 100, 2)
            }
        }
        
        return result
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "image_path": image_path
        }


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main function for command-line usage"""
    
    if len(sys.argv) < 2:
        print("="*70)
        print("CIFAKE Image Detector - Inference Tool")
        print("="*70)
        print("\nUsage:")
        print("  python simple_inference.py <image_path>")
        print("\nExample:")
        print("  python simple_inference.py archive/test/FAKE/image123.png")
        print("\nOptions:")
        print("  python simple_inference.py <image_path> <model_path>")
        print("="*70)
        return
    
    image_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else 'cifake_cnn.pth'
    
    # Check if files exist
    if not os.path.exists(image_path):
        print(f"❌ Error: Image not found: {image_path}")
        return
    
    if not os.path.exists(model_path):
        print(f"❌ Error: Model not found: {model_path}")
        print(f"Please train the model first using: python cifake_detector.py")
        return
    
    # Run prediction
    print("\n" + "="*70)
    print("ANALYZING IMAGE...")
    print("="*70)
    
    result = predict_image(image_path, model_path)
    
    if result['success']:
        print(f"\n📷 Image: {result['image_path']}")
        print(f"\n🎯 Prediction: {result['prediction']}")
        print(f"✅ Confidence: {result['confidence']}%")
        print(f"\n📊 Probability Distribution:")
        print(f"   FAKE: {result['probabilities']['FAKE']}%")
        print(f"   REAL: {result['probabilities']['REAL']}%")
        
        # Interpretation
        confidence = result['confidence']
        if confidence >= 95:
            interpretation = "Very High Confidence - Model is extremely certain"
        elif confidence >= 85:
            interpretation = "High Confidence - Strong prediction"
        elif confidence >= 70:
            interpretation = "Moderate Confidence - Reliable prediction"
        elif confidence >= 50:
            interpretation = "Low Confidence - Near decision boundary"
        else:
            interpretation = "Very Low Confidence - Prediction uncertain"
        
        print(f"\n💡 Interpretation: {interpretation}")
        
        print("\n" + "="*70 + "\n")
    else:
        print(f"\n❌ Error: {result['error']}")
        print("="*70 + "\n")


def batch_predict(image_folder, model_path='cifake_cnn.pth'):
    """
    Predict multiple images in a folder.
    
    Args:
        image_folder: Path to folder containing images
        model_path: Path to saved model
    
    Returns:
        list of prediction results
    """
    results = []
    
    # Get all image files
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
    image_files = [f for f in os.listdir(image_folder) 
                   if f.lower().endswith(image_extensions)]
    
    print(f"\nFound {len(image_files)} images in {image_folder}")
    print("Processing...\n")
    
    for img_file in image_files:
        img_path = os.path.join(image_folder, img_file)
        result = predict_image(img_path, model_path)
        results.append(result)
        
        if result['success']:
            print(f"✓ {img_file}: {result['prediction']} ({result['confidence']}%)")
        else:
            print(f"✗ {img_file}: Error")
    
    # Summary
    if results:
        successful = [r for r in results if r['success']]
        fake_count = sum(1 for r in successful if r['prediction'] == 'FAKE')
        real_count = sum(1 for r in successful if r['prediction'] == 'REAL')
        
        print(f"\n{'='*70}")
        print(f"Summary:")
        print(f"  Total Images: {len(results)}")
        print(f"  Successful: {len(successful)}")
        print(f"  FAKE: {fake_count}")
        print(f"  REAL: {real_count}")
        print(f"{'='*70}\n")
    
    return results


# ============================================================================
# API-STYLE USAGE EXAMPLES
# ============================================================================

if __name__ == "__main__":
    # Command-line interface
    main()
    
    # Example for programmatic usage:
    """
    # Single image prediction
    result = predict_image('path/to/image.jpg')
    print(result)
    
    # Batch prediction
    results = batch_predict('path/to/image/folder')
    for r in results:
        print(r['prediction'], r['confidence'])
    """