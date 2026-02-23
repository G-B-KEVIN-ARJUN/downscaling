import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import os
import glob
from tqdm import tqdm

# Import the Scheduler
from torch.optim.lr_scheduler import CosineAnnealingLR

# --- MODEL SELECTION ---
# Upgraded to the Semantic Compressor with MoE and Rate Modulation
from src.model import SemanticCompressor as StudentModel

# Import the New SLA Loss (DINOv2 + Edge + Pixel)
from src.loss import SLATeacherLoss

# --- 1. Simple Dataset Loader ---
class SimpleImageDataset(Dataset):
    def __init__(self, folder_path):
        self.files = glob.glob(os.path.join(folder_path, "*.jpg")) + \
                     glob.glob(os.path.join(folder_path, "*.png"))
        
        # We still feed it 512x512. The model handles the 96x96 bottleneck internally.
        self.transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor() # 0-1 range
        ])

    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.files[idx]).convert('RGB')
            return self.transform(img)
        except Exception as e:
            print(f"Error loading {self.files[idx]}: {e}")
            return torch.zeros(3, 512, 512)

# --- 2. Main Training Setup ---
def train():
    # CONFIG
    IMG_DIR = r"C:/distilled_sam/data/visdrone/VisDrone_Dataset/VisDrone2019-DET-train/images/" 
    BATCH_SIZE = 4
    
    # SLA Learning Rate
    LR = 1e-3 
    
    EPOCHS = 50
    SAVE_NAME = "sla_student_model.pth" 

    # SETUP
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f" [INFO] Device: {device}")
    print(f" [INFO] Training Model: SLA {StudentModel.__name__} (MoE + Rate Modulated)")

    # Load Model
    student = StudentModel().to(device)
    optimizer = optim.AdamW(student.parameters(), lr=LR, weight_decay=1e-5)
    
    # Scheduler
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    
    # Load DINOv2 SLA Loss
    teacher_loss_fn = SLATeacherLoss(device=device)

    # Load Data
    dataset = SimpleImageDataset(IMG_DIR)
    if len(dataset) == 0:
        print("[ERROR] No images found in data/ folder!")
        return
        
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    scaler = torch.amp.GradScaler('cuda')

    # --- 3. Training Loop ---
    print(" [INFO] Starting SLA Training (DINOv2 + Edge + MoE)...")
    
    for epoch in range(EPOCHS):
        total_loss = 0
        pbar = tqdm(dataloader)
        
        for high_res in pbar:
            high_res = high_res.to(device)
            batch_size = high_res.size(0)
            
            # --- VARIABLE RATE SAMPLING ---
            # We randomly sample a target bitrate for this specific batch.
            # 0.0 = Max Compression (Rely heavily on DINOv2 semantics)
            # 1.0 = High Quality (Rely more on Pixel/Edge accuracy)
            rate_lambda = torch.rand((batch_size, 1), device=device)
            
            with torch.amp.autocast('cuda'):
                # 1. Forward Pass (Returns Reconstructed Image and the 96x96 Latent)
                reconstructed, latent_z = student(high_res, rate_lambda) 
                
                # 2. Calculate Losses (Now unpacks 3 values from DINOv2 Loss)
                l_semantic, l_edge, l_pix = teacher_loss_fn(high_res, reconstructed)
                
                # --- SLA WEIGHT CONFIGURATION ---
                # DINOv2 semantic feature matching is our absolute priority (10.0)
                # Edge keeps the boundaries sharp (2.0)
                # Pixel loss keeps the colors somewhat grounded (1.0)
                loss = (10.0 * l_semantic) + (2.0 * l_edge) + (1.0 * l_pix)

            # 3. Backward Pass
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            
            # Gradient Clipping (Crucial for MoE routing stability)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0) 
            
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item()
            
            # Show stats
            current_lr = optimizer.param_groups[0]['lr']
            pbar.set_description(f"Ep {epoch+1} | Loss: {loss.item():.4f} (Sem: {l_semantic.item():.3f}) | LR: {current_lr:.2e}")

        # Step the scheduler
        scheduler.step()

        # Save Checkpoint
        if (epoch+1) % 10 == 0:
            torch.save(student.state_dict(), f"sla_student_ep{epoch+1}.pth")
            torch.save(student.state_dict(), SAVE_NAME)
            print(f" [SAVE] Saved to {SAVE_NAME}")

if __name__ == "__main__":
    train()