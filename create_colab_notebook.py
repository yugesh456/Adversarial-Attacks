
import json
import os

# Define the notebook structure
notebook = {
 "cells": [],
 "metadata": {
  "accelerator": "GPU",
  "colab": {
   "provenance": []
  },
  "kernelspec": {
   "display_name": "Python 3",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.10.12"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 0
}

def add_markdown(source):
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.split("\n")]
    })

def add_code(source):
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.split("\n")]
    })

# NOTEBOOK CONTENT GENERATION

# 1. Header
add_markdown("# Adversarial Machine Learning in Autonomous Vehicles\n\nThis notebook demonstrates adversarial attacks (FGSM/PGD) and defense mechanisms (Autoencoders) on perception systems (ResNet, YOLOv8).")

# 2. Setup
add_markdown("## 1. Setup and Installation")
add_code("""
!pip install adversarial-robustness-toolbox torch torchvision numpy opencv-python matplotlib pillow ultralytics scikit-learn tqdm
import os
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("src", exist_ok=True)
""")

# 3. Data Download
add_markdown("## 2. Download Data\nWe download a sample stop sign image.")
add_code("""
!wget -O data/stop_sign.png https://raw.githubusercontent.com/karth-code/mock-repo/main/stop_sign.png || curl -o data/stop_sign.png https://images.unsplash.com/photo-1572625287720-639599540c66?q=80&w=640&auto=format&fit=crop 
# Note: Since we don't have a guaranteed public URL, let's use a reliable placeholder or generate one.
# For this demo, we will generate a simple synthetic stop sign if download fails or just use the code below to ensure we have something.

from PIL import Image, ImageDraw, ImageFont
import numpy as np

def create_stop_sign():
    img = Image.new('RGB', (224, 224), color=(135, 206, 235)) # Blue sky
    draw = ImageDraw.Draw(img)
    # Red Octagon
    # draw.regular_polygon not available in old PIL, manually drawing
    # Approximation
    cx, cy, r = 112, 112, 80
    points = [
        (cx + r * np.cos(theta), cy + r * np.sin(theta))
        for theta in np.linspace(np.pi/8, 2*np.pi + np.pi/8, 9)[:-1]
    ]
    draw.polygon(points, fill='red', outline='white')
    # Text (simplified)
    # draw.text((cx-30, cy-10), "STOP", fill='white')
    img.save("data/stop_sign.png")
    print("Created synthetic stop sign at data/stop_sign.png")

if not os.path.exists("data/stop_sign.png") or os.path.getsize("data/stop_sign.png") < 1000:
    create_stop_sign()
""")

# 4. Basic Attack
add_markdown("## 3. Basic Attack (FGSM on ResNet18)")
# Read basic_attack_demo.py content
with open("src/basic_attack_demo.py", "r") as f:
    basic_code = f.read()
    # Modify for Colab display
    basic_code = basic_code.replace("plt.show()", "") # Matplotlib inline handles it usually
    # basic_code = basic_code.replace("if __name__ == \"__main__\":\n    main()", "main()")
add_code(basic_code)

# 5. YOLO Attack
add_markdown("## 4. Advanced Attack (PGD on YOLOv8)")
with open("src/yolo_pgd_attack.py", "r") as f:
    yolo_code = f.read()
add_code(yolo_code)

# 6. Defense
add_markdown("## 5. Defense (Autoencoder detection)")
with open("src/defense_autoencoder.py", "r") as f:
    defense_code = f.read()
add_code(defense_code)


# Save
with open("Adversarial_Attacks_Colab.ipynb", "w") as f:
    json.dump(notebook, f, indent=1)

print("Notebook generated successfully: Adversarial_Attacks_Colab.ipynb")
