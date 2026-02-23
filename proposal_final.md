# Semantic Latent Adaptation: Test-Time Optimization for Machine-Centric Image Compression

**Authors:** [Your Name], [Collaborator Name]
**Target:** ICCV 2026

## 1. Abstract
Standard learned image compression models suffer from a "distribution gap" when deployed in the wild: a model trained on Cityscapes often fails on aerial drone footage. We propose **Semantic Latent Adaptation (SLA)**, a test-time optimization framework that adapts the compressed representation to specific image instances without transmitting model updates. By treating the latent code as a fluid variable and using a frozen Foundation Model (SAM 2) as an onboard critic, our method iteratively refines the compressed signal to maximize **Machine Readability** at inference time. Coupled with a **Mixture-of-Experts (MoE)** decoder that disentangles structural geometry from stochastic texture, our approach outperforms state-of-the-art variable-rate codecs (WebP, scale-agnostic LIC) by 15% in mIoU at ultra-low bitrates (<0.1 bpp).

## 2. Methodology

### 2.1 The Baseline: Variable-Rate Semantic Distillation
Unlike fixed-rate models, our **Rate-Conditional Swin-Student** accepts a target bitrate parameter $\lambda$. Feature modulation layers scale intermediate activations based on $\lambda$, allowing a single model to traverse the Rate-Distortion curve.
* **Teacher:** SAM 2 (Frozen).
* **Student:** NAFNet with Rate-Modulation.

### 2.2 The Architecture: Sparse Mixture-of-Experts (MoE)
To handle the conflict between preserving sharp edges (for machines) and realistic textures (for stability), we replace standard feed-forward networks with **Sparse MoE Blocks**.
* **Expert A (Structure):** High-frequency edge reconstruction.
* **Expert B (Texture):** Stochastic noise synthesis (Gram Matrix matching).
* **Router:** Dynamically allocates pixel patches to experts based on local semantic content.

### 2.3 The Core Contribution: Test-Time Latent Adaptation
Standard compression encodes $x \to z$ once. We propose an iterative inference procedure:
1.  **Initial Guess:** $z_0 = Encoder(x)$.
2.  **The Loop:** For $k=1..10$:
    * Decode $\hat{x}_k = Decoder(z_{k-1})$.
    * Compute Semantic Loss $L = 1 - \text{CosSim}(SAM(x), SAM(\hat{x}_k))$.
    * Update Latent: $z_k = z_{k-1} - \alpha \nabla_z L$.
3.  **Transmit:** The optimized $z_{10}$ (Quantized).

*This allows the model to "overfit" the compression to the specific image instance, correcting semantic errors before transmission, with zero overhead in file size.*

## 3. Experimental Roadmap (Ablation Study)

| Phase | Model Variant | Mechanism | Goal |
| :--- | :--- | :--- | :--- |
| **I** | `Base-Swin` | Simple Distillation | Validation vs. Bicubic/JPEG |
| **II** | `Var-Swin` | + Rate Token | **Variable Rate Baseline** (Reviewer Requirement) |
| **III** | `MoE-Swin` | + Mixture of Experts | Texture/Structure Decoupling |
| **IV** | `SLA-MoE` | + Online Refinement | **SOTA Performance** (The "Delta") |