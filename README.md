# Adversarial Attacks on Autonomous Vehicle Perception

## Project Overview
This project explores adversarial machine learning in the context of autonomous vehicles.
The goal is to demonstrate attacks (FGSM/PGD), detection mechanisms, and mitigation strategies on perception models.

## Structure
- `src/`: Source code.
  - `basic_attack_demo.py`: A starter script demonstrating an FGSM attack on a ResNet18 model using ART.
- `data/`: Data directory containing sample images and attack results.
- `models/`: Directory for saving/loading models.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
### Run the Basic FGSM Attack Demo
To run the starter demo which attacks a ResNet18 model with a stop sign image:

```bash
# Windows (PowerShell) - Fix for OpenMP error if needed
$env:KMP_DUPLICATE_LIB_OK="TRUE"
python src/basic_attack_demo.py
```

### Run the YOLOv8 PGD Attack (Task 1)
To run the advanced PGD attack on YOLOv8 (which blinds the model to the Stop Sign):

```bash
$env:KMP_DUPLICATE_LIB_OK="TRUE"
python src/yolo_pgd_attack.py
```
This generates `data/yolo_attack_result.png`.

### Run the Defense Mechanism (Task 2)
To train an Autoencoder and attempt to detect the attack:

```bash
python src/defense_autoencoder.py
```
This generates `data/detection_result.png`.

