# Semantic Latent Adaptation: Test-Time Optimization for Machine-Centric Image Compression

**Authors:** [Your Name], [Collaborator Name]
**Target Venue:** ICCV 2026 / CVPR 2026
**Status:** Proposal Phase

---

## 1. Abstract
The deployment of visual Foundation Models on edge devices is severely bottlenecked by uplink bandwidth constraints. Traditional codecs (WebP, JPEG) are optimized for human perceptual fidelity (PSNR), often discarding the high-frequency structural geometry critical for machine vision. While prior work has explored task-aware downscaling for specific networks, generalizing these representations for Foundation Models remains an open challenge. We propose **Semantic Latent Adaptation (SLA)**, a novel compression framework that optimizes for **universal Machine Readability** at inference time. We distill the semantic knowledge of a Foundation Model (SAM 2) into a lightweight, variable-rate **Swin-Transformer Student**. Crucially, we introduce an **Instance-Adaptive Inference** loop where a distilled Proxy Critic (MobileSAM) iteratively refines the latent code on-device prior to transmission. Coupled with a Sparse Mixture-of-Experts (MoE) decoder that disentangles structural geometry from stochastic texture, our approach shifts the cost from expensive transmission to cheap local compute. Preliminary experiments indicate SLA provides significant gains in downstream segmentation and detection accuracy at ultra-low bitrates (<0.1 bpp) compared to both standard codecs and learned resampling baselines.

---

## 2. Introduction & Prior Art

### 2.1 Extending Task-Aware Compression
The concept of optimizing image downscaling for downstream tasks was pioneered by Kim et al. (2018). However, such early methods optimized an autoencoder for a specific, narrow CNN (e.g., super-resolution). We extend this paradigm to the Foundation Model era. Instead of training for a single downstream task, we distill the generalized, zero-shot feature space of SAM 2, aiming to create a "universal machine-readable latent" that benefits a wide variety of downstream architectures.

### 2.2 The Distribution Gap & Compute Trade-off
Models trained on static datasets often suffer semantic collapse when exposed to out-of-distribution edge data (e.g., drone footage). We hypothesize that on modern Edge AI hardware (e.g., Jetson Orin Nano), trading ~200-500ms of local compute to refine the latent representation is highly favorable compared to the multi-second latency of transmitting uncompressed data over constrained IoT or Satellite links.

---

## 3. Methodology

### 3.1 Variable-Rate Semantic Distillation
Our base architecture is a Rate-Conditional Swin-Transformer (NAFNet backbone). By injecting a target rate parameter $\lambda$ into feature modulation layers, a single model traverses the Rate-Distortion (R-D) curve without requiring retraining.

### 3.2 The Proxy Critic Refinement Loop (SLA)
To adapt to novel image instances without transmitting model weight updates, we optimize the latent code $z$ directly:
1.  **Initial Encode:** $z_0 = Encoder(x, \lambda)$.
2.  **Test-Time Training:** Over $k$ steps, we decode $\hat{x}_k$, evaluate it against a lightweight on-device **Proxy Critic (MobileSAM)**, and perform gradient descent: $z_k \leftarrow z_{k-1} - \alpha \nabla L_{proxy}$.
3.  **Transmission:** The optimized, quantized $z_k$ is transmitted.

### 3.3 Disentangling Texture via Mixture-of-Experts
We replace standard FFN blocks with a **Top-K Sparse MoE layer** in the decoder. A router dynamically allocates patches to experts specializing in either high-frequency boundaries or stochastic textures. To empirically validate expert specialization, we will conduct **Routing Visualization analysis** to map expert activation to semantic features.

---

## 4. Evaluation Protocol & Ablation Strategy

### 4.1 Addressing Metric Circularity: Cross-Architecture Evaluation
Optimizing latents via MobileSAM and testing via SAM 2 risks metric overfitting. To prove true semantic generalization, the decompressed images will be evaluated on **strictly held-out tasks and architectures**:
1.  **Zero-Shot Panoptic Segmentation:** Mask2Former.
2.  **Real-Time Object Detection:** YOLOv11.

### 4.2 The Upscaling Confound Ablation
To prove our performance gains stem from the learned latent representation and not a favorable interaction with Bicubic interpolation, we will evaluate the refined latents across multiple upscaling mechanisms: Nearest Neighbor, Bilinear, Bicubic, and FSRCNN.

### 4.3 Experimental Roadmap & Baselines

We will benchmark against standard codecs (JPEG, WebP) and learned downscaling state-of-the-art (**CARAFE**, Content-Adaptive Resampling).

| Phase | Model Variant | Mechanism / Goal | Evaluation Target |
| :--- | :--- | :--- | :--- |
| **I** | `Swin-Base` | Variable-Rate Distillation Baseline | vs. Bicubic & CARAFE |
| **II** | `Swin-MoE` | Texture/Structure Decoupling | MoE Routing Visualization |
| **III** | `SLA-Oracle` | Refinement w/ full SAM 2 | Theoretical Upper Bound |
| **IV** | `SLA-Proxy` | Refinement w/ MobileSAM | Edge Latency Profiling |

---

## 5. References
1. Kim, J., et al. (2018). *Task-Aware Image Downscaling.* ECCV.
2. Kirillov, A., et al. (2023). *Segment Anything.* ICCV.
3. Wang, J., et al. (2019). *CARAFE: Content-Aware ReAssembly of FEatures.* ICCV.
4. Zhang, C., et al. (2023). *MobileSAM: Lightweight Mobile Segment Anything.*