
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO
import requests
import os
from PIL import Image
import cv2
import matplotlib.pyplot as plt

# ART imports
from art.estimators.object_detection import PyTorchObjectDetector
from art.estimators.classification import PyTorchClassifier
from art.attacks.evasion import ProjectedGradientDescent

class YOLOv8ARTWrapper(nn.Module):
    """
    Wrapper for YOLOv8 to make it compatible with ART's expectation.
    ART expects the model to return a list of dictionaries with 'boxes', 'labels', 'scores'.
    """
    def __init__(self, model_path="yolov8n.pt"):
        super().__init__()
        self.model = YOLO(model_path)
        
    def forward(self, x):
        """
        x: Batch of images [N, C, H, W], normalized to [0, 1].
        """
        self.model.train() # Force training mode to get raw gradients and avoid inference-only ops
        
        # YOLOv8 expects images as numpy arrays (H, W, C) in [0, 255] or torch tensors
        # Check input type
        if isinstance(x, torch.Tensor):
            # Convert to [0, 255]
            x = x * 255
        
        # In training mode, model(x) returns a list of 3 tensors (the detection heads)
        # FORCE: We need the raw model output for gradients to flow.
        # The underlying pytorch model is usually at self.model.model
        
        # x is [N, 3, H, W]
        preds = self.model.model(x)
        
        # YOLOv8 output is [N, 84, 8400] (for 640x640) -> [Batch, 4+Classes, Anchors]
        # We need to decode this into boxes, scores, and labels for ART.
        # BUT, ART's PyTorchObjectDetector will calculate loss based on this output.
        # If we use ART's standard object detection loss, we need specific format.
        # Alternatively, we can let the model return the raw output and use a custom loss
        # or stick to the high-level compatibility if we just want to run the attack (which needs gradients).
        
        # For simplicity in this demo, we will try to just return the raw predictions
        # and see if we can trick ART.
        # However, PyTorchObjectDetector computes loss inside `compute_loss`.
        # We might need to subclass PyTorchObjectDetector if the output format doesn't match.
        
        # Let's RETURN the raw output and see if we can use a custom loss or if ART has a YOLOv8 specific support?
        # ART 1.15+ has support for YOLOv5. YOLOv8 is similar but head is different.
        
        return preds

def memory_efficient_attack():
    print("Initializing YOLOv8 PGD Attack...")
    
    # 1. Load YOLO model
    # We use the raw PyTorch model inside Ultralytics
    yolo = YOLO("yolov8n.pt") 
    model = yolo.model 
    
    # 2. Define ART Detector
    # We need to handle input shape and normalization.
    # YOLOv8 expects [0, 1] inputs if we pass tensors? or [0, 255]?
    # Actually Ultralytics preprocessing usually divides by 255.
    # Let's verify: model.yaml usually says scale: 1/255.
    
    # Wrapper or use direct model?
    # We need to define a loss function that ART can optimize against.
    # The standard object detection loss is complex (box + obj + class).
    # For *untargeted* evasion (hiding the object), we can try to minimize confidence of the correct class.
    
    # Let's simplify: Attack the classification logits for "Stop Sign".
    # Stop Sign is class 11 in COCO (which YOLOv8 is trained on). 
    # (Check COCO names: 0=person... 11=stop sign)
    
    class YoloV8Wrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
            self.model.train() # IMPORTANT: Train mode allows gradients
        
        def forward(self, x):
            # Force Head to be in training mode to avoid inference ops
            # yolo.model is DetectionModel. yolo.model.model is the Sequential.
            # The last layer is the Detect Head.
            try:
                self.model.model[-1].train()
            except:
                pass
            self.model.train()

            preds = self.model(x)
            
            # Extract list of feature maps
            tensor_list = []
            
            # If training mode worked, preds should be a list of tensors
            if isinstance(preds, list):
                tensor_list = preds
            elif isinstance(preds, tuple):
                # Probably (inference_out, feature_maps)
                # Feature maps is the second element
                if len(preds) > 1:
                    if isinstance(preds[1], list):
                        tensor_list = preds[1]
                    else:
                        tensor_list = [preds[1]]
                else:
                    tensor_list = [preds[0]]
            elif isinstance(preds, dict):
                 # Try values
                 for v in preds.values():
                     if isinstance(v, list):
                         tensor_list.extend(v)
                     elif isinstance(v, torch.Tensor):
                         tensor_list.append(v)
            
            # Filter non-tensors
            tensor_list = [t for t in tensor_list if isinstance(t, torch.Tensor)]

            if not tensor_list:
                print(f"ERROR: Could not find tensors in preds of type {type(preds)}")
                # Return dummy to avoid crash, though gradients will fail
                return torch.zeros(x.shape[0], 1, requires_grad=True).to(x.device)

            flat_preds = torch.cat([p.reshape(p.shape[0], -1) for p in tensor_list], dim=1)
            return flat_preds

    wrapped_model = YoloV8Wrapper(model)
    
    # 3. Custom Loss for Attack
    class BlindnessLoss(nn.Module):
        def __init__(self):
            super().__init__()
            
        def forward(self, preds, targets=None):
            # preds is now [B, TotalFeatures]
            # Minimize mean activation
            loss = torch.mean(torch.sigmoid(preds))
            
            # PGD Maximizes Loss.
            # We want to MINIMIZE activation.
            # So Loss = -Activation.
            # PGD Max(-Act) => Min(Act).
            return -loss

    # 4. Setup ART Classifier (Abusing Classifier for generic gradient generation)
    # Since we defined a custom loss, we can use PyTorchClassifier instead of ObjectDetector 
    # because we are just treating the output as a tensor to optimize.
    
    art_classifier = PyTorchClassifier(
        model=wrapped_model,
        loss=BlindnessLoss(),
        optimizer=torch.optim.Adam(wrapped_model.parameters(), lr=0.01),
        input_shape=(3, 640, 640),
        nb_classes=80,
        clip_values=(0.0, 1.0) # We will operate in 0-1 range
    )
    
    # 5. Load and Preprocess Image
    img_path = os.path.join("data", "stop_sign.png")
    img = Image.open(img_path).convert("RGB")
    img = img.resize((640, 640)) # YOLO standard size
    img_np = np.array(img).astype(np.float32) / 255.0
    img_np = np.transpose(img_np, (2, 0, 1)) # [C, H, W]
    img_batch = np.expand_dims(img_np, axis=0) # [1, C, H, W]
    
    # 6. Verify Baseline
    print("Verifying baseline detection...")
    # We use the original yolo object for easy inference result parsing
    res = yolo.predict(source=img, verbose=False) 
    # Check if stop sign is detected
    found = False
    for box in res[0].boxes:
        if int(box.cls) == 11: # Stop sign
            print(f"Baseline: Stop Sign detected with conf {float(box.conf):.4f}")
            found = True
    if not found:
        print("Baseline: Stop Sign NOT detected! (Image might be too zoomed or different)")

    # 7. Perform PGD Attack
    print("Running PGD Attack (Target: Hide Stop Sign)...")
    
    # Note: untargeted attack maximizes the loss function
    pgd = ProjectedGradientDescent(estimator=art_classifier, eps=0.05, eps_step=0.01, max_iter=20)
    
    # Ensure gradients are working
    x_adv = pgd.generate(x=img_batch)
    
    # Reset model to eval mode for verification
    try:
        model.eval()
        if hasattr(model, 'model') and len(model.model) > 0:
            model.model[-1].eval()
    except:
        pass

    # 8. Verify Attack
    print("Verifying attack result...")
    # Convert x_adv back to image for YOLO
    adv_img_np = np.transpose(x_adv[0], (1, 2, 0)) # [H, W, C]
    adv_img_uint8 = (adv_img_np * 255).astype(np.uint8)
    adv_pil = Image.fromarray(adv_img_uint8)
    
    res_adv = yolo.predict(source=adv_pil, verbose=False)
    found_adv = False
    for box in res_adv[0].boxes:
        if int(box.cls) == 11:
            print(f"Attack: Stop Sign detected with conf {float(box.conf):.4f}")
            found_adv = True
            
    if not found_adv:
        print("SUCCESS: Stop Sign hidden successfully!")
    else:
        print("FAILURE: Stop Sign still detected (try more iterations or higher eps).")

    # 9. Save Comparison
    adv_pil.save(os.path.join("data", "yolo_attack_result.png"))
    print("Saved adversarial image to data/yolo_attack_result.png")

if __name__ == "__main__":
    memory_efficient_attack()
