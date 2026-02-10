
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Simple Autoencoder for 64x64 images (patches of traffic signs)
class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),  # [32, 32, 32]
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), # [64, 16, 16]
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), # [128, 8, 8]
            nn.ReLU()
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1), # [64, 16, 16]
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), # [32, 32, 32]
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 3, stride=2, padding=1, output_padding=1),  # [3, 64, 64]
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

# Dataset that augments a single image to simulate a dataset
class SingleImageDataset(Dataset):
    def __init__(self, image_path, size=500, transform=None):
        self.image_path = image_path
        self.size = size
        self.transform = transform
        self.image = Image.open(image_path).convert('RGB')
        
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        if self.transform:
            return self.transform(self.image)
        return self.image

def train_autoencoder():
    print("Training Defense Autoencoder...")
    
    # 1. Setup Data
    # We will train on augments of the clean stop sign
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor()
    ])
    
    dataset = SingleImageDataset("data/stop_sign.png", size=200, transform=transform)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    # 2. Setup Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mae = Autoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(mae.parameters(), lr=0.001)
    
    # 3. Train Loop
    epochs = 50
    for epoch in range(epochs):
        loss_val = 0
        for batch in dataloader:
            batch = batch.to(device)
            optimizer.zero_grad()
            output = mae(batch)
            loss = criterion(output, batch)
            loss.backward()
            optimizer.step()
            loss_val += loss.item()
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss_val/len(dataloader):.6f}")
            
    # 4. Save Model
    torch.save(mae.state_dict(), os.path.join("models", "autoencoder_defense.pth"))
    print("Autoencoder saved.")
    return mae

def detect_attack(model, clean_img_path, adv_img_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor()
    ])
    
    # Load and process images
    clean = Image.open(clean_img_path).convert('RGB')
    adv = Image.open(adv_img_path).convert('RGB')
    
    clean_t = transform(clean).unsqueeze(0).to(device)
    adv_t = transform(adv).unsqueeze(0).to(device)
    
    # Reconstruct
    with torch.no_grad():
        recon_clean = model(clean_t)
        recon_adv = model(adv_t)
        
    # Calculate MSE
    mse_clean = nn.functional.mse_loss(recon_clean, clean_t).item()
    mse_adv = nn.functional.mse_loss(recon_adv, adv_t).item()
    
    print("\n--- Detection Results ---")
    print(f"Clean Image Reconstruction Error (MSE): {mse_clean:.6f}")
    print(f"Adversarial Image Reconstruction Error (MSE): {mse_adv:.6f}")
    
    # Sensitivity: If Adv MSE is significantly different (higher)
    # Note: Sometimes Adv MSE is lower if noise simplifies the texture for the AE.
    # But typically high-freq noise is hard to reconstruct -> High MSE.
    
    threshold = mse_clean * 1.2 
    print(f"Detection Threshold: {threshold:.6f}")
    
    if mse_adv > threshold:
        print("ALERT: Adversarial Attack Detected! (High Reconstruction Error)")
    elif mse_adv > mse_clean * 1.05 and mse_adv < mse_clean:
         print("Warning: Anomalous pattern (MSE drop). Potential attack or artifact.")
    else:
        print("No attack detected (MSE within normal range).")
        print("Note: The attack might be too subtle (low epsilon) for this detector.")
        
    # Plot
    fig, ax = plt.subplots(2, 2, figsize=(8, 8))
    ax[0,0].imshow(clean_t.cpu().squeeze().permute(1,2,0))
    ax[0,0].set_title(f"Clean (MSE: {mse_clean:.4f})")
    ax[0,1].imshow(recon_clean.cpu().squeeze().permute(1,2,0))
    ax[0,1].set_title("Reconstructed Clean")
    
    ax[1,0].imshow(adv_t.cpu().squeeze().permute(1,2,0))
    ax[1,0].set_title(f"Adversarial (MSE: {mse_adv:.4f})")
    ax[1,1].imshow(recon_adv.cpu().squeeze().permute(1,2,0))
    ax[1,1].set_title("Reconstructed Adversarial")
    
    plt.savefig("data/detection_result.png")
    print("Detection visualization saved to data/detection_result.png")

if __name__ == "__main__":
    trained_model = train_autoencoder()
    
    # We expect yolo_attack_result.png to exist from the previous task. 
    # If not, use generic attack result or copy stop sign to verify clean detection.
    clean_path = "data/stop_sign.png"
    adv_path = "data/yolo_attack_result.png"
    
    if os.path.exists(adv_path):
        detect_attack(trained_model, clean_path, adv_path)
    elif os.path.exists("data/attack_result.png"):
        print("Using Basic FGSM result for detection test...")
        detect_attack(trained_model, clean_path, "data/attack_result.png")
    else:
        print("No attack result found to test detection.")
