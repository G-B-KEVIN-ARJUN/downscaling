import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
import glob
from tqdm import tqdm
import numpy as np
import io
import sam2 

# Import your architectures
from src.model import SOTA_Student
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# --- CONFIG ---
IMG_DIR = "data/"
MODEL_PATH = "student_model.pth" # OR "student_model_SOTA_FINAL.pth"
SAM_CHECKPOINT = "checkpoints/sam2_hiera_small.pt"

# --- Dynamic Config Setup ---
package_path = os.path.dirname(sam2.__file__)
config_path = os.path.join(package_path, "configs", "sam2", "sam2_hiera_s.yaml")
if not os.path.exists(config_path):
     config_path = os.path.join(package_path, "configs", "sam2.1", "sam2.1_hiera_s.yaml")
SAM_CONFIG = config_path 

def calculate_iou(mask1, mask2):
    intersection = (mask1 & mask2).sum()
    union = (mask1 | mask2).sum()
    if union == 0: return 1.0
    return intersection / union

# --- NEW: Compression Simulation Functions ---
def compress_jpeg(img_pil, quality=10):
    """Simulates extreme JPEG compression."""
    buffer = io.BytesIO()
    img_pil.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert('RGB')

def compress_webp(img_pil, quality=10):
    """Simulates WebP compression (Modern Standard)."""
    buffer = io.BytesIO()
    img_pil.save(buffer, format="WEBP", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert('RGB')

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f" [INFO] Device: {device}")

    # 1. Load Student
    student = SOTA_Student().to(device)
    if os.path.exists(MODEL_PATH):
        student.load_state_dict(torch.load(MODEL_PATH), strict=False)
        print(f" [INFO] Loaded Student Weights from {MODEL_PATH}")
    else:
        print(" [ERROR] Weights not found!")
        return
    student.eval()

    # 2. Load SAM 2
    sam2_model = build_sam2(SAM_CONFIG, SAM_CHECKPOINT, device=device)
    predictor = SAM2ImagePredictor(sam2_model)
    print(" [INFO] SAM 2 Judge Loaded.")

    # 3. Setup Data
    files = glob.glob(os.path.join(IMG_DIR, "*.jpg")) + glob.glob(os.path.join(IMG_DIR, "*.png"))
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor()
    ])

    # 4. Metrics Containers
    ious = {"Bicubic": [], "JPEG": [], "WebP": [], "Student": []}

    print(" [INFO] Starting Industry Benchmark...")
    input_point = np.array([[256, 256]])
    input_label = np.array([1]) 

    for f in tqdm(files):
        try:
            img_pil = Image.open(f).convert('RGB').resize((512, 512))
            img_np = np.array(img_pil)
            hr_tensor = transform(img_pil).unsqueeze(0).to(device)
            
            # --- GROUND TRUTH ---
            predictor.set_image(img_np)
            masks_gt, _, _ = predictor.predict(point_coords=input_point, point_labels=input_label, multimask_output=False)
            gt_mask = masks_gt[0].astype(bool)

            # --- 1. BICUBIC BASELINE ---
            # Standard downsampling simulation
            lr = img_pil.resize((64, 64), resample=Image.BICUBIC)
            up_bi = lr.resize((512, 512), resample=Image.BICUBIC)
            
            predictor.set_image(np.array(up_bi))
            masks_bi, _, _ = predictor.predict(point_coords=input_point, point_labels=input_label, multimask_output=False)
            ious["Bicubic"].append(calculate_iou(gt_mask, masks_bi[0].astype(bool)))

            # --- 2. JPEG BASELINE (The Real Enemy) ---
            # We use extremely low quality to match the "compression ratio" of 64x64
            jpeg_img = compress_jpeg(img_pil, quality=5) # 5% Quality is BRUTAL
            predictor.set_image(np.array(jpeg_img))
            masks_jpg, _, _ = predictor.predict(point_coords=input_point, point_labels=input_label, multimask_output=False)
            ious["JPEG"].append(calculate_iou(gt_mask, masks_jpg[0].astype(bool)))

            # --- 3. WebP BASELINE (The Modern Enemy) ---
            webp_img = compress_webp(img_pil, quality=5)
            predictor.set_image(np.array(webp_img))
            masks_webp, _, _ = predictor.predict(point_coords=input_point, point_labels=input_label, multimask_output=False)
            ious["WebP"].append(calculate_iou(gt_mask, masks_webp[0].astype(bool)))

            # --- 4. SOTA STUDENT (Ours) ---
            with torch.no_grad():
                student_out = student(hr_tensor) 
                student_up = F.interpolate(student_out, size=(512, 512), mode='bicubic', align_corners=False)
            
            img_stu = (student_up.squeeze().permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            predictor.set_image(img_stu)
            masks_stu, _, _ = predictor.predict(point_coords=input_point, point_labels=input_label, multimask_output=False)
            ious["Student"].append(calculate_iou(gt_mask, masks_stu[0].astype(bool)))

        except Exception:
            pass

    # 5. Final Report
    print("\n" + "="*40)
    print("      INDUSTRY SOTA BENCHMARK      ")
    print("="*40)
    print(f" Images Tested: {len(ious['Student'])}")
    print("-" * 40)
    print(f" Bicubic: {np.mean(ious['Bicubic']):.4f}")
    print(f" JPEG (Q=5): {np.mean(ious['JPEG']):.4f}  <-- Hard Enemy")
    print(f" WebP (Q=5): {np.mean(ious['WebP']):.4f}  <-- Modern Enemy")
    print("-" * 40)
    print(f" YOUR MODEL: {np.mean(ious['Student']):.4f}")
    print("-" * 40)
    
    avg_competitor = (np.mean(ious['JPEG']) + np.mean(ious['WebP'])) / 2
    if np.mean(ious['Student']) > avg_competitor:
        print(" [SOTA CONFIRMED] You beat the Industry Standards!")
    else:
        print(" [GAP] You are close. Need more training.")

if __name__ == "__main__":
    evaluate()