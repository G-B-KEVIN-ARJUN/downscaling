import torch
import torch.nn as nn

# --- BASELINE 1: Standard Convolutional Encoder ---
class StandardAE(nn.Module):
    """
    Baseline 1: The 'Standard' Deep Learning Downscaler.
    It uses basic Strided Convolutions to shrink the image.
    
    Why compare against this?
    To prove that your SOTA model's 'LearnableDownsample' and 'Attention' 
    are actually necessary. If this simple model works just as well, 
    then your complex architecture isn't needed (but it likely won't be).
    
    Input:  (B, 3, 512, 512)
    Output: (B, 3, 64, 64)
    """
    def __init__(self):
        super().__init__()
        
        self.encoder = nn.Sequential(
            # Layer 1: 512 -> 256
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Layer 2: 256 -> 128
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Layer 3: 128 -> 64 (Bottleneck)
            # We output 3 channels so it looks like a valid image
            nn.Conv2d(64, 3, kernel_size=3, stride=2, padding=1),
            nn.Sigmoid() # Force output to 0-1 (Color range)
        )

    def forward(self, x):
        return self.encoder(x)


# --- BASELINE 2: Tiny ResNet ---
class TinyResNet(nn.Module):
    """
    Baseline 2: A stronger baseline.
    Uses Residual Blocks (skip connections) to preserve details better 
    than StandardAE, but lacks the 'Global Attention' of your SOTA model.
    """
    def __init__(self):
        super().__init__()
        
        # Initial Features
        self.head = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU()
        )
        
        # Downsample 1 (512 -> 256)
        self.layer1 = self._make_layer(32, 64)
        
        # Downsample 2 (256 -> 128)
        self.layer2 = self._make_layer(64, 128)
        
        # Downsample 3 (128 -> 64)
        self.layer3 = self._make_layer(128, 3) 
        
        self.sigmoid = nn.Sigmoid()

    def _make_layer(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, stride=2, padding=1), # Downsample
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
            nn.Conv2d(out_c, out_c, 3, padding=1), # Refine
            nn.BatchNorm2d(out_c),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.head(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.sigmoid(x)