import torch
import torch.nn as nn
import torch.nn.functional as F

# --- 1. Sub-Modules: NAFNet Basics ---
class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class SimplifiedChannelAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(c, c, 1)

    def forward(self, x):
        return x * self.conv(self.pool(x))

# --- 2. Variable-Rate Modulator ---
class RateModulator(nn.Module):
    """Injects the target bitrate lambda into the feature maps."""
    def __init__(self, channels):
        super().__init__()
        self.scale = nn.Linear(1, channels)
        self.shift = nn.Linear(1, channels)

    def forward(self, x, rate_lambda):
        # rate_lambda shape: [Batch, 1]
        s = self.scale(rate_lambda).unsqueeze(-1).unsqueeze(-1)
        b = self.shift(rate_lambda).unsqueeze(-1).unsqueeze(-1)
        return x * (1 + s) + b

# --- 3. Mixture of Experts (MoE) Layer ---
class TopKRouter(nn.Module):
    def __init__(self, channels, num_experts=4, k=2):
        super().__init__()
        self.k = k
        # 1x1 Conv acts as a spatial linear layer for pixel-wise routing
        self.linear = nn.Conv2d(channels, num_experts, 1)

    def forward(self, x):
        logits = self.linear(x) # [B, Experts, H, W]
        weights = F.softmax(logits, dim=1)
        top_weights, top_indices = torch.topk(weights, self.k, dim=1)
        # Normalize so selected experts sum to 1
        top_weights = top_weights / (top_weights.sum(dim=1, keepdim=True) + 1e-6)
        return top_weights, top_indices

class VisionMoE(nn.Module):
    """Replaces the standard FFN with specialized Texture/Structure experts."""
    def __init__(self, channels, num_experts=4, k=2):
        super().__init__()
        self.num_experts = num_experts
        self.router = TopKRouter(channels, num_experts, k)
        
        # Create Expert Networks (Simple 1x1 Conv FFNs)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels * 2, 1),
                SimpleGate(),
                nn.Conv2d(channels, channels, 1)
            ) for _ in range(num_experts)
        ])

    def forward(self, x):
        top_weights, top_indices = self.router(x)
        out = torch.zeros_like(x)
        
        # Soft-routing implementation optimized for standard PyTorch
        for i, expert in enumerate(self.experts):
            expert_out = expert(x)
            # Create a mask for where this expert was selected
            mask = (top_indices == i)
            for j in range(self.router.k):
                # Apply the specific weight for this expert
                out += mask[:, j:j+1, :, :] * top_weights[:, j:j+1, :, :] * expert_out
                
        return out

# --- 4. The Main Block ---
class MoENAFBlock(nn.Module):
    def __init__(self, c, num_experts=4):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(c) # Using BN instead of LN for Edge Speed
        self.conv1 = nn.Conv2d(c, c * 2, 1)
        self.conv2 = nn.Conv2d(c * 2, c * 2, 3, padding=1, groups=c * 2) # Depthwise
        self.sg = SimpleGate()
        self.sca = SimplifiedChannelAttention(c)
        self.conv3 = nn.Conv2d(c, c, 1)
        
        self.rate_mod = RateModulator(c)
        
        self.norm2 = nn.BatchNorm2d(c)
        self.moe = VisionMoE(c, num_experts)
        
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, x, rate_lambda):
        # Spatial Block
        identity = x
        x = self.norm1(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = self.sca(x)
        x = self.conv3(x)
        x = self.rate_mod(x, rate_lambda)
        x = identity + x * self.beta
        
        # MoE FFN Block
        identity = x
        x = self.norm2(x)
        x = self.moe(x)
        return identity + x * self.gamma

# --- 5. The SLA Autoencoder ---
class SemanticCompressor(nn.Module):
    """The full 512 -> 96 -> 512 Pipeline."""
    def __init__(self, embed_dim=32):
        super().__init__()
        
        # ENCODER (512 -> 96 via strided convolutions)
        self.encoder_intro = nn.Conv2d(3, embed_dim, 3, stride=2, padding=1) # 256
        self.encoder_body = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim*2, 3, stride=2, padding=1), # 128
            nn.GELU(),
            nn.AdaptiveAvgPool2d((96, 96)) # Bottleneck Floor
        )
        self.quantizer = nn.Identity() # Placeholder for actual entropy bottleneck
        
        # DECODER (96 -> 512 via MoE and Upsampling)
        self.decoder_intro = nn.Conv2d(embed_dim*2, embed_dim, 1)
        self.moe_blocks = nn.ModuleList([
            MoENAFBlock(embed_dim, num_experts=4),
            MoENAFBlock(embed_dim, num_experts=4)
        ])
        self.upsampler = nn.Sequential(
            nn.Upsample(size=(512, 512), mode='bilinear', align_corners=False),
            nn.Conv2d(embed_dim, 3, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x, rate_lambda):
        # 1. Encode to Latent
        z = self.encoder_intro(x)
        z = self.encoder_body(z)
        z = self.quantizer(z)
        
        # 2. Decode & Modulate
        out = self.decoder_intro(z)
        for block in self.moe_blocks:
            out = block(out, rate_lambda)
            
        # 3. Reconstruct
        return self.upsampler(out), z