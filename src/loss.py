import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

class SLATeacherLoss(nn.Module):
    def __init__(self, device="cuda"):
        super().__init__()
        print(" [INFO] Loading DINOv2-s Teacher for Loss...")
        self.teacher = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').to(device).eval()
        
        for p in self.teacher.parameters():
            p.requires_grad = False
            
        self.preprocess = transforms.Compose([
            transforms.Resize((518, 518), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.l1_loss = nn.L1Loss()

    def edge_loss(self, y_true, y_pred):
        # Simple Sobel/Laplacian approximation
        diff_h = torch.abs(y_true[:, :, 1:, :] - y_true[:, :, :-1, :])
        diff_w = torch.abs(y_true[:, :, :, 1:] - y_true[:, :, :, :-1])
        
        pred_diff_h = torch.abs(y_pred[:, :, 1:, :] - y_pred[:, :, :-1, :])
        pred_diff_w = torch.abs(y_pred[:, :, :, 1:] - y_pred[:, :, :, :-1])
        
        return torch.mean((diff_h - pred_diff_h)**2) + torch.mean((diff_w - pred_diff_w)**2)

    def forward(self, hr_img, recon_img):
        # 1. Semantic Loss (DINOv2)
        # Scale to [0, 1] if not already, then preprocess
        hr_tensor = self.preprocess(hr_img)
        recon_tensor = self.preprocess(recon_img)
        
        with torch.no_grad():
            hr_feat = self.teacher(hr_tensor)
            
        recon_feat = self.teacher(recon_tensor)
        
        l_semantic = 1.0 - F.cosine_similarity(hr_feat, recon_feat, dim=1).mean()
        
        # 2. Structural Edge Loss
        l_edge = self.edge_loss(hr_img, recon_img)
        
        # 3. Pixel Baseline
        l_pix = self.l1_loss(hr_img, recon_img)
        
        return l_semantic, l_edge, l_pix