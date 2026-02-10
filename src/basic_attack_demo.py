
import os
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# ART imports
from art.estimators.classification import PyTorchClassifier
from art.attacks.evasion import FastGradientMethod

def main():
    print("Initializing Adversarial Attack Demo...")
    
    # 1. Load Pre-trained Model (ResNet18)
    print("Loading ResNet18 model...")
    # We use the default weights
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    
    # We need to handle normalization. 
    # Standard ImageNet normalization: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    # ART expects the input to be in the range [0, 1] (typical settings).
    # We'll create a sequential module that normalizes inputs before passing to ResNet
    class NormalizedModel(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
            self.normalize = transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
            
        def forward(self, x):
            # x is expected to be [N, C, H, W] in range [0, 1]
            x_norm = self.normalize(x)
            return self.model(x_norm)

    model.eval()
    wrapped_model = NormalizedModel(model)

    # 2. Define ART Classifier
    # Input shape: (3, 224, 224)
    # Clip values: [0, 1]
    classifier = PyTorchClassifier(
        model=wrapped_model,
        clip_values=(0, 1),
        loss=nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam(wrapped_model.parameters(), lr=0.01),
        input_shape=(3, 224, 224),
        nb_classes=1000
    )

    # 3. Load and Preprocess Image
    image_path = os.path.join("data", "stop_sign.png")
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return

    print(f"Loading image from {image_path}...")
    img_pil = Image.open(image_path).convert("RGB")
    
    # Resize to 224x224
    transform_pipeline = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor() # Converts to [C, H, W] and [0,1]
    ])
    
    img_tensor = transform_pipeline(img_pil)
    # Add batch dimension: [1, 3, 224, 224]
    img_numpy = img_tensor.unsqueeze(0).numpy()

    # 4. Baseline Prediction
    print("Predicting on original image...")
    predictions = classifier.predict(img_numpy)
    original_class_id = np.argmax(predictions, axis=1)[0]
    
    # Get class name (we'll just use the ID if we don't have the label map handy, 
    # but ResNet18 919 is 'street_sign' which is close to stop sign, or 920 'traffic_light')
    print(f"Original Prediction Class ID: {original_class_id}")
    # Confidence
    confidence = np.max(predictions)
    print(f"Confidence: {confidence:.4f}")

    # 5. Perform Attack (FGSM)
    print("Generating adversarial example using FGSM...")
    # eps=0.1 means we can change each pixel by at most 0.1 (in 0-1 scale)
    attacker = FastGradientMethod(estimator=classifier, eps=0.1)
    
    x_adv = attacker.generate(x=img_numpy)

    # 6. Prediction on Adversarial Example
    adv_predictions = classifier.predict(x_adv)
    adv_class_id = np.argmax(adv_predictions, axis=1)[0]
    adv_confidence = np.max(adv_predictions)
    
    print(f"Adversarial Prediction Class ID: {adv_class_id}")
    print(f"Adversarial Confidence: {adv_confidence:.4f}")
    
    if original_class_id != adv_class_id:
        print("SUCCESS: Attack fooled the model!")
    else:
        print("FAILURE: Attack did not change the prediction (try increasing eps).")

    # 7. Visualization
    # Convert back to [H, W, C] for plotting
    original_img_plot = np.transpose(img_numpy[0], (1, 2, 0))
    adv_img_plot = np.transpose(x_adv[0], (1, 2, 0))
    perturbation = adv_img_plot - original_img_plot
    
    # Scale perturbation for visibility (0.5 + 10*diff to make it gray-centered and visible)
    perturbation_plot = np.clip(perturbation * 10 + 0.5, 0, 1)

    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.title(f"Original\nClass: {original_class_id}\nConf: {confidence:.2f}")
    plt.imshow(original_img_plot)
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.title("Perturbation (Enhanced)")
    plt.imshow(perturbation_plot)
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.title(f"Adversarial (FGSM)\nClass: {adv_class_id}\nConf: {adv_confidence:.2f}")
    plt.imshow(adv_img_plot)
    plt.axis('off')
    
    output_path = os.path.join("data", "attack_result.png")
    plt.savefig(output_path)
    print(f"Result saved to {output_path}")

if __name__ == "__main__":
    main()
