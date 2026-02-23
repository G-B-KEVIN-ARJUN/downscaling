import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import os
import glob
import numpy as np
import math

# --- MODEL ---
from src.model import SemanticCompressor as StudentModel

# CONFIG
TEST_IMAGE_PATH = r"C:\distilled_sam\data\visdrone\VisDrone_Dataset\VisDrone2019-DET-train\images\0000008_03499_d_0000043.jpg" 
MODEL_PATH = "sla_student_model.pth"

def calculate_psnr(img1, img2):
    mse = F.mse_loss(img1, img2)
    if mse == 0:
        return float('inf')
    return 20 * math.log10(1.0) - 10 * math.log10(mse.item())

def calculate_iou(mask_gt, mask_pred, num_classes=21):
    ious = []
    for cls in range(1, num_classes):
        m_gt = (mask_gt == cls)
        m_pr = (mask_pred == cls)
        intersection = np.logical_and(m_gt, m_pr).sum()
        union = np.logical_or(m_gt, m_pr).sum()
        if union > 0:
            ious.append(intersection / union)
    return np.mean(ious) if ious else 0.0

def visualize_and_evaluate():
    if not os.path.exists(TEST_IMAGE_PATH):
        files = glob.glob("data/*.jpg") + glob.glob("data/*.png")
        if len(files) > 0:
            img_path = files[0]
        else:
            print(f"[ERROR] No images found in data/ folder.")
            return
    else:
        img_path = TEST_IMAGE_PATH

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load the SLA Model
    model = StudentModel().to(device) 
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device), strict=False)
    else:
        print(f"[WARN] {MODEL_PATH} not found. Running with untrained weights.")
    model.eval()

    # 2. Load Machine Evaluators (Independent Tasks)
    print("[INFO] Loading DeepLabV3 (Segmentation) & ResNet50 (Classification)...")
    
    # Segmentation Evaluator
    seg_weights = models.segmentation.DeepLabV3_ResNet50_Weights.DEFAULT
    seg_evaluator = models.segmentation.deeplabv3_resnet50(weights=seg_weights).to(device).eval()
    seg_norm = transforms.Normalize(mean=seg_weights.transforms().mean, std=seg_weights.transforms().std)

    # Classification Evaluator
    cls_weights = models.ResNet50_Weights.DEFAULT
    cls_evaluator = models.resnet50(weights=cls_weights).to(device).eval()
    cls_norm = transforms.Normalize(mean=cls_weights.transforms().mean, std=cls_weights.transforms().std)
    imagenet_classes = cls_weights.meta["categories"]

    # 3. Load & Preprocess Image
    original = Image.open(img_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((512, 512)), 
        transforms.ToTensor()
    ])
    input_tensor = transform(original).unsqueeze(0).to(device)

    # 4. Run Inference
    rate_lambda = torch.tensor([[0.5]], device=device) # Target mid-rate
    
    print("[INFO] Running Inference...")
    with torch.no_grad():
        # A. Your Model
        student_recon, _ = model(input_tensor, rate_lambda)
        
        # B. Standard Bicubic Baseline (512 -> 96 -> 512)
        bicubic_96 = F.interpolate(input_tensor, size=(96, 96), mode='bicubic', align_corners=False)
        bicubic_recon = F.interpolate(bicubic_96, size=(512, 512), mode='bicubic', align_corners=False)

        # --- EVALUATION METRICS ---
        print("\n[INFO] Calculating Multi-Task Metrics...")
        
        # 1. Human Metric (PSNR)
        psnr_bicubic = calculate_psnr(input_tensor, bicubic_recon)
        psnr_student = calculate_psnr(input_tensor, student_recon)

        # 2. Segmentation Metric (DeepLabV3 mIoU)
        mask_gt = seg_evaluator(seg_norm(input_tensor))['out'][0].argmax(0).cpu().numpy()
        mask_bicubic = seg_evaluator(seg_norm(bicubic_recon))['out'][0].argmax(0).cpu().numpy()
        mask_student = seg_evaluator(seg_norm(student_recon))['out'][0].argmax(0).cpu().numpy()
        
        iou_bicubic = calculate_iou(mask_gt, mask_bicubic)
        iou_student = calculate_iou(mask_gt, mask_student)

        # 3. Classification Metric (ResNet50 Top-1)
        # Get Ground Truth Class from High-Res Image
        logits_gt = cls_evaluator(cls_norm(input_tensor))
        class_idx_gt = logits_gt.argmax(dim=1).item()
        class_name_gt = imagenet_classes[class_idx_gt]
        
        # Check if compressed images trigger the SAME class, and with what confidence
        logits_bic = cls_evaluator(cls_norm(bicubic_recon))
        logits_stu = cls_evaluator(cls_norm(student_recon))
        
        conf_bicubic = torch.softmax(logits_bic, dim=1)[0, class_idx_gt].item() * 100
        conf_student = torch.softmax(logits_stu, dim=1)[0, class_idx_gt].item() * 100

        pred_idx_bic = logits_bic.argmax(dim=1).item()
        pred_idx_stu = logits_stu.argmax(dim=1).item()
        
        match_bic = "YES" if pred_idx_bic == class_idx_gt else f"NO ({imagenet_classes[pred_idx_bic][:10]})"
        match_stu = "YES" if pred_idx_stu == class_idx_gt else f"NO ({imagenet_classes[pred_idx_stu][:10]})"

    # 5. Print Results
    print("================================================================")
    print(" MULTI-TASK QUANTITATIVE EVALUATION (96x96 Bottleneck)")
    print(f" Target Class (Ground Truth): {class_name_gt}")
    print("================================================================")
    print(f" Metric                  | Bicubic Baseline | SLA Student")
    print("-" * 64)
    print(f" Seg (mIoU)              | {iou_bicubic:.4f}           | {iou_student:.4f}")
    print(f" Class Match (Top-1)     | {match_bic:<16} | {match_stu:<16}")
    print(f" Class Confidence        | {conf_bicubic:.1f}%            | {conf_student:.1f}%")
    print(f" Human (PSNR)            | {psnr_bicubic:.2f} dB         | {psnr_student:.2f} dB")
    print("================================================================\n")

    # 6. Save Image with Metrics in Title
    fig, ax = plt.subplots(1, 3, figsize=(18, 6))

    ax[0].imshow(input_tensor.squeeze().permute(1, 2, 0).cpu().clamp(0, 1))
    ax[0].set_title(f"Original (512px)\nGT Class: {class_name_gt[:20]}")
    ax[0].axis('off')

    ax[1].imshow(bicubic_recon.squeeze().permute(1, 2, 0).cpu().clamp(0, 1))
    ax[1].set_title(f"Bicubic Baseline\nmIoU: {iou_bicubic:.4f} | PSNR: {psnr_bicubic:.1f}dB\nConf: {conf_bicubic:.1f}% | Match: {match_bic}")
    ax[1].axis('off')

    ax[2].imshow(student_recon.squeeze().permute(1, 2, 0).cpu().clamp(0, 1))
    ax[2].set_title(f"SLA Student\nmIoU: {iou_student:.4f} | PSNR: {psnr_student:.1f}dB\nConf: {conf_student:.1f}% | Match: {match_stu}")
    ax[2].axis('off')

    plt.tight_layout()
    plt.savefig("result_sla_multitask.png", dpi=150)
    print("[SUCCESS] Saved 'result_sla_multitask.png'.")

if __name__ == "__main__":
    visualize_and_evaluate()