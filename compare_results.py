import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import os
import math

# Import your models
from src.model import SOTA_Student      # Your Main Model
from src.model2 import StandardAE       # Your Baseline Model

# CONFIG
TEST_IMAGE = "data/image_6d3e59.png"   # Pick your best test image
MODEL_SOTA_PATH = "student_model.pth"   # Path to trained SOTA
MODEL_AE_PATH = "student_ae.pth"        # Path to trained AE (You need to train it first!)

def calculate_psnr(img1, img2):
    """Calculates Peak Signal-to-Noise Ratio (higher is better)"""
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100
    PIXEL_MAX = 255.0
    return 20 * math.log10(PIXEL_MAX / math.sqrt(mse))

def compare():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Comparison Mode | Device: {device}")

    # 1. Load Data
    if not os.path.exists(TEST_IMAGE):
        print(f"[ERROR] Could not find {TEST_IMAGE}")
        return
    
    original_pil = Image.open(TEST_IMAGE).convert('RGB')
    transform = transforms.Compose([transforms.Resize((512, 512)), transforms.ToTensor()])
    high_res = transform(original_pil).unsqueeze(0).to(device)
    
    # Prepare Ground Truth for PSNR (Convert to Numpy 0-255)
    gt_np = (high_res.squeeze().permute(1, 2, 0).cpu().numpy() * 255).astype(np.float32)

    # 2. Define Models to Compare
    models = {
        "Bicubic (Baseline)": None,   # No weights needed
        "Standard AE": StandardAE().to(device),
        "SOTA Student": SOTA_Student().to(device)
    }

    # 3. Load Weights (Skip if not trained yet)
    if os.path.exists(MODEL_SOTA_PATH):
        models["SOTA Student"].load_state_dict(torch.load(MODEL_SOTA_PATH, map_location=device))
    else:
        print(f"[WARN] {MODEL_SOTA_PATH} not found. SOTA score will be random.")

    if os.path.exists(MODEL_AE_PATH):
        models["Standard AE"].load_state_dict(torch.load(MODEL_AE_PATH, map_location=device))
    else:
        print(f"[WARN] {MODEL_AE_PATH} not found. AE score will be random.")

    print("\n" + "="*40)
    print(f"{'Model Name':<20} | {'PSNR (dB)':<10} | {'Status'}")
    print("="*40)

    # 4. Run Comparison Loop
    for name, model in models.items():
        with torch.no_grad():
            if name == "Bicubic (Baseline)":
                # Standard math downscaling
                downscaled = F.interpolate(high_res, size=(64, 64), mode='bicubic', align_corners=False)
            else:
                # Neural inference
                model.eval()
                downscaled = model(high_res)

            # UPSCALING for comparison (Back to 512 to match Original)
            # We use Bicubic to upscale because we are testing the quality of the DOWNscaled information.
            reconstructed = F.interpolate(downscaled, size=(512, 512), mode='bicubic', align_corners=False)
            
            # Convert to Numpy for Metric Calc
            rec_np = (reconstructed.squeeze().permute(1, 2, 0).cpu().numpy() * 255).astype(np.float32)
            
            # Calculate PSNR
            score = calculate_psnr(gt_np, rec_np)
            
            print(f"{name:<20} | {score:.2f} dB   | Done")

    print("="*40)
    print("[INFO] NOTE: Higher PSNR is usually better for pixels,")
    print("       but check IoU (Semantics) for your Paper!")

if __name__ == "__main__":
    compare()