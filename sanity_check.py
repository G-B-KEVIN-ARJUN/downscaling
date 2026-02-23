import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import glob
from torchvision import transforms

try:
    from transformers import CLIPVisionModelWithProjection, CLIPImageProcessor
except ImportError:
    print(" [ERROR] Please install transformers: pip install transformers")
    exit()

# --- CONFIG ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def run_teacher_showdown():
    print(f" [INFO] Device: {DEVICE}")
    print(" [INFO] Loading DINOv2 (ViT-Large) from Meta...")
    # Loading the Large variant of DINOv2 (~300M parameters)
    dino_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14').to(DEVICE).eval()
    
    # DINOv2 Preprocessing
    dino_prep = transforms.Compose([
        transforms.Resize((518, 518), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print(" [INFO] Loading CLIP (ViT-Large) from OpenAI...")
    # Loading CLIP-Large (The biggest competitor to DINOv2)
    clip_model = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-large-patch14").to(DEVICE).eval()
    clip_prep = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14")

    img_files = glob.glob("data/*.jpg") + glob.glob("data/*.png")
    if not img_files:
        print(" [ERROR] No images found in data/ folder!")
        return
    image_path = img_files[0]
    print(f"\n [INFO] Testing image: {image_path}\n")

    # 1. Base Image
    img_pil = Image.open(image_path).convert("RGB")
    
    # Extract Ground Truth Features (High-Res)
    with torch.no_grad():
        # DINOv2 HR Feature
        dino_tensor_hr = dino_prep(img_pil).unsqueeze(0).to(DEVICE)
        dino_feat_hr = dino_model(dino_tensor_hr)
        
        # CLIP HR Feature
        clip_inputs_hr = clip_prep(images=img_pil, return_tensors="pt").to(DEVICE)
        clip_feat_hr = clip_model(**clip_inputs_hr).image_embeds

    # 2. The Sweep
    resolutions = [32, 64, 96, 128, 192, 256]
    
    print("================================================================")
    print(" TEACHER SHOWDOWN: DINOv2-Large vs CLIP-Large")
    print("================================================================")
    print(f" {'Resolution':<12} | {'DINOv2 Sim':<15} | {'CLIP Sim':<15} | {'Winner'}")
    print("-" * 64)

    for res in resolutions:
        # Simulate Bottleneck
        img_lr = img_pil.resize((res, res), Image.BICUBIC)
        img_recon = img_lr.resize((518, 518), Image.BICUBIC) # Resize up for visual fairness
        
        with torch.no_grad():
            # DINOv2 LR Feature
            dino_tensor_lr = dino_prep(img_recon).unsqueeze(0).to(DEVICE)
            dino_feat_lr = dino_model(dino_tensor_lr)
            dino_sim = F.cosine_similarity(dino_feat_hr, dino_feat_lr, dim=1).item()
            
            # CLIP LR Feature
            clip_inputs_lr = clip_prep(images=img_recon, return_tensors="pt").to(DEVICE)
            clip_feat_lr = clip_model(**clip_inputs_lr).image_embeds
            clip_sim = F.cosine_similarity(clip_feat_hr, clip_feat_lr, dim=1).item()
            
        # Determine who held onto the meaning better
        if dino_sim > clip_sim:
            winner = "DINOv2"
        elif clip_sim > dino_sim:
            winner = "CLIP"
        else:
            winner = "Tie"
            
        print(f" {res}x{res:<9} | {dino_sim:.4f}          | {clip_sim:.4f}          | {winner}")
    print("================================================================\n")

if __name__ == "__main__":
    run_teacher_showdown()