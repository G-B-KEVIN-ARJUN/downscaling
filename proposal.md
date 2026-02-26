# Dynamic Semantic-Aware Image Downscaling (SAD): Bandwidth-Conditioned Test-Time Optimization for Edge Vision

**Authors:** Arjun G. B., [Collaborator Name]  
**Target Venue:** CVPR 2026 / ICCV 2026  
**Status:** Phase III - Dynamic Resolution & Domain Adaptation

---

## 1. Abstract

As visual data proliferates in edge computing environments (e.g., UAVs, IoT sensors), dynamically adjusting image resolution to match fluctuating network bandwidth is a standard requirement. However, traditional downscaling codecs (Bicubic, JPEG, WebP) are strictly "Task-Agnostic." They treat extreme compression (e.g., 64x64) with the same mathematical averaging as mild compression (e.g., 256x256), inevitably destroying the high-frequency semantic boundaries critical for downstream AI tasks.

We propose **Dynamic Semantic-Aware Downscaling (SAD)**, a framework that acts as a variable-rate semantic codec. By distilling the universal visual features of DINOv2-Large into a lightweight Swin-Transformer, we condition the network on real-time bandwidth constraints using **Feature-wise Linear Modulation (FiLM)**. This target resolution modulates a Mixture-of-Experts (MoE) bottleneck, dynamically routing image patches based on available capacity: prioritizing crucial geometric structures at extreme compression while hallucinating semantic textures at lighter compression. Our initial fixed-resolution proofs demonstrate that SAD correctly preserves global context (e.g., identifying "Valleys" vs. "Mountains") where standard mathematical downscaling triggers severe AI hallucinations.

---

## 2. Methodology & Architecture

Our architecture shifts from a fixed spatial bottleneck to a dynamic mapping function:

$$\mathbb{R}^{512 \times 512 \times 3} \times R \to \mathbb{R}^{R \times R \times 3}$$

where $R$ is the target resolution dictated by current edge bandwidth limits.

### 2.1 Bandwidth-Conditioned Routing (FiLM + MoE)

Instead of training separate models for different resolutions, the Swin-Student acts as a universal downscaler via a conditioned Soft-MoE router.

1. **Resolution Embedding:** A target dimension $R \in \{64, 96, 128, 256\}$ is passed through a lightweight Multi-Layer Perceptron (MLP) to generate scaling ($\gamma$) and shifting ($\beta$) vectors.
2. **FiLM Modulation:** These vectors modulate the Swin-Transformer's feature maps mathematically:
$$F_{modulated} = \gamma(R) \cdot F_{encoded} + \beta(R)$$
ensuring PyTorch tensor shapes remain static while injecting resolution awareness.
3. **Dynamic Expert Routing:** The Soft-MoE Router receives these modulated features and assigns patches based on capacity:
   - **Low-Bandwidth (e.g., $R=64$):** The router shifts into "survival mode," assigning nearly all patches to the **Structure Expert** to preserve high-frequency Laplacian edges (preventing object blending).
   - **High-Bandwidth (e.g., $R=256$):** The router assigns patches to the **Semantic Expert**, capturing nuanced textures to perfectly mimic the DINOv2 teacher's embedding.

### 2.2 Feature-Space Distillation

The model is trained entirely via Self-Supervised Knowledge Distillation, optimizing for semantic utility rather than human-perceptual PSNR:

$$L_{total} = \lambda_{sem}L_{DINOv2} + \lambda_{edge}L_{Laplacian} + \lambda_{pix}L_{1}$$

- **Semantic Loss ($L_{DINOv2}$):** Minimizes $1 - \text{CosineSimilarity}$ between the frozen Teacher's 512px embedding and the Student's dynamically reconstructed $R \times R$ embedding.

### 2.3 Instance-Adaptive Inference (SLA Loop)

To combat out-of-distribution Edge AI environments, we deploy a test-time optimization loop. A lightweight local proxy critic (e.g., MobileSAM) evaluates the generated downscaled image and backpropagates a semantic loss directly into the pixel grid, effectively "sharpening" the image's geometry with minimal latency (<50ms).

---

## 3. Proof of Concept: Fixed-Resolution Validation

Before implementing the dynamic FiLM parameter, we validated our semantic distillation approach at a fixed extreme bottleneck ($R=96$).

### 3.1 The "Valley" Discovery (Global Context Preservation)

Standard Bicubic downscaling distorted a mountain landscape so severely that a ResNet50 classifier hallucinated a "brown bear" (0.7%). Our SLA Student, despite having a lower human-perceptual PSNR, preserved the global semantic structure, leading the classifier to correctly identify the scene as a "valley" (1.2%).

### 3.2 VisDrone Quantitative Baseline (Aerial Edge AI)

On the VisDrone-2019 dataset, our model achieves superior metric preservation against mathematical baselines at extreme compression.

---

## 4. Experimental Roadmap

1. **Phase I — Offline Distillation:** Pre-computing DINOv2-Large feature embeddings for the 2.1GB VisDrone dataset to eliminate computational bottlenecks during training.
2. **Phase II — Dynamic Range Training:** Upgrading the Student model with FiLM layers and training across a randomized continuous spectrum of $R$ values per batch.
3. **Phase III — Benchmarking:** Generating rate-distortion curves (mAP and mIoU vs. Bitrate) comparing Dynamic SAD against Bicubic, JPEG (Q=1–10), and WebP across the $64 \to 256$ resolution spectrum.

---

## 5. References

1. Oquab, M., et al. (2023). *DINOv2: Learning Robust Visual Features without Supervision.*
2. Perez, E., et al. (2018). *FiLM: Visual Reasoning with a General Conditioning Layer.* AAAI. — The dynamic resolution modulation architecture.
3. Kim, J., et al. (2018). *Task-Aware Image Downscaling.* ECCV.
4. Shazeer, N., et al. (2017). *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.* ICLR.