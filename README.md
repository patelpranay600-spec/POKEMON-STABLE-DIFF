# Mini-SD Pokémon: Latent Diffusion From Scratch

![PyTorch](https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?logo=pytorch&logoColor=white)
![Precision](https://img.shields.io/badge/Precision-BF16-76B900?logo=nvidia&logoColor=white)
![Hardware](https://img.shields.io/badge/Trained%20On-RTX%205060%208GB-76B900?logo=nvidia&logoColor=white)
![Demo](https://img.shields.io/badge/Demo-Hugging%20Face%20Spaces-FFD21E?logo=huggingface&logoColor=black)

A from-scratch implementation of a **Stable Diffusion-style Latent Diffusion Model (LDM)** trained on the Pokémon BLIP Captions dataset using a single consumer **NVIDIA RTX 5060 (8 GB VRAM)**.

The project implements a custom conditional denoising U-Net, a deterministic DDIM sampler, Classifier-Free Guidance (CFG), and an interactive Gradio dashboard deployed on Hugging Face Spaces using ZeroGPU.

**Live Demo:** [Try Mini-SD Pokémon on Hugging Face Spaces](https://huggingface.co/spaces/pr007p/POKEMON_STABLE_DIFF)

<p align="center">
  <img src="generated_pokemon.png" alt="Mini-SD Pokémon generated sample" width="420"/>
</p>

---

## Table of Contents

- [Project Overview](#project-overview)
- [Training Progression](#training-progression)
- [System Architecture](#system-architecture)
- [MiniUNetV2 Architecture](#miniunetv2-architecture)
- [Key Implementation Details](#key-implementation-details)
- [Repository Structure](#repository-structure)
- [Installation and Quickstart](#installation-and-quickstart)
- [Generating Images](#generating-images)
- [Best Prompts to Try](#best-prompts-to-try)
- [Hardware and Performance](#hardware-and-performance)
- [Limitations and Future Work](#limitations-and-future-work)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

Mini-SD Pokémon explores whether a Stable Diffusion-style text-to-image generation pipeline can be implemented and trained from scratch within the memory constraints of an 8 GB consumer GPU.

Instead of training the entire Stable Diffusion ecosystem, the project uses pretrained components for perceptual compression and text understanding while training the central diffusion model from random initialization.

The pipeline consists of:

1. **VAE:** Compresses images into a lower-dimensional latent representation.
2. **CLIP:** Converts textual descriptions into contextual embeddings.
3. **Denoising U-Net:** Learns to predict and remove noise from latent representations, conditioned on text.
4. **DDIM:** Performs iterative latent denoising during inference.
5. **Classifier-Free Guidance:** Improves prompt adherence during image generation.

### What makes this project interesting?

- Trains a custom diffusion U-Net from scratch.
- Runs on a single RTX 5060 with only 8 GB VRAM.
- Uses native BF16 mixed precision.
- Implements DDIM sampling and CFG.
- Uses offline latent and text-embedding caching to reduce training overhead.
- Includes EMA-based model stabilization.
- Provides a publicly accessible interactive inference interface.

---

## Training Progression

The following grids demonstrate how the model evolved throughout 800 training epochs.

All grids were generated using the **same fixed seed (`42`)**, `CFG = 5.5`, and `50` DDIM sampling steps.

Four fixed prompts were used:

1. Top-left: *A drawing of a blue water dragon Pokémon with big eyes.*
2. Top-right: *A cartoon of a cute yellow electric mouse Pokémon.*
3. Bottom-left: *A drawing of a red fire lizard Pokémon with a flame on its tail.*
4. Bottom-right: *A cartoon of a green grass turtle Pokémon.*

### Epoch 1–200: Learning Basic Visual Structure

| Epoch 1 — Pure Noise | Epoch 100 — Color & Ink Emergence | Epoch 200 — Early Silhouettes |
|:---:|:---:|:---:|
| ![Epoch 1](samples/epoch_0001.png) | ![Epoch 100](samples/epoch_0100.png) | ![Epoch 200](samples/epoch_0200.png) |

### Epoch 300–500: Learning Anatomy and Style

| Epoch 300 — Pose & Anatomy | Epoch 400 — Clean Outlines | Epoch 500 — Cel-Shading |
|:---:|:---:|:---:|
| ![Epoch 300](samples/epoch_0300.png) | ![Epoch 400](samples/epoch_0400.png) | ![Epoch 500](samples/epoch_0500.png) |

### Epoch 600–800: Structural Refinement

| Epoch 600 — Structural Refinement | Epoch 700 — High-Contrast Forms | Epoch 800 — Final Checkpoint |
|:---:|:---:|:---:|
| ![Epoch 600](samples/epoch_0600.png) | ![Epoch 700](samples/epoch_0700.png) | ![Epoch 800](samples/epoch_0800.png) |

### What the Model Learned

- **Epoch 1:** Pure Gaussian latent noise decoded through the pretrained VAE.
- **Epoch 100:** Emergence of white backgrounds, prompt-matched color palettes, and black ink-like borders.
- **Epochs 200–400:** Global anatomy and spatial arrangements begin stabilizing, producing centered creatures with recognizable limbs and poses.
- **Epochs 500–800:** Improved cel-shading, linework, visual structure, and text-to-image alignment.

The progression illustrates how a relatively small denoising network can learn a recognizable visual distribution through iterative latent-space denoising.

---

## System Architecture

The pipeline separates perceptual compression and text encoding from the computationally expensive diffusion training process.

This design makes it possible to train the denoising network within an 8 GB VRAM budget.

### Component Overview

| Component | Implementation | Input / Output | Training Status |
|:---|:---|:---|:---|
| VAE Encoder/Decoder | `stabilityai/sd-vae-ft-mse` | `256×256×3` ↔ `32×32×4` | Frozen |
| Text Encoder | `openai/clip-vit-base-patch32` | 77 tokens → `[77, 512]` | Frozen |
| Denoising U-Net | Custom `MiniUNetV2` | `[B, 4, 32, 32]` → `[B, 4, 32, 32]` | **Trained from scratch** |
| Noise Scheduler | Scaled linear beta schedule | 1000 diffusion timesteps | Fixed |
| Sampler | Custom deterministic DDIM | 50 inference steps | **Implemented from scratch** |
| Guidance | Classifier-Free Guidance | Conditional + unconditional predictions | Implemented |

### End-to-End Pipeline

```text
                  TRAINING PIPELINE
                  =================

       Pokémon Image + BLIP Caption
                    |
           +--------+--------+
           |                 |
           v                 v
      Pretrained VAE     Pretrained CLIP
           |                 |
           v                 v
       Image Latents     Text Embeddings
           |                 |
           +--------+--------+
                    |
             Offline Caching
                    |
                    v
             Noise Injection
                    |
                    v
             MiniUNetV2
                    |
                    v
           Noise Prediction
                    |
                    v
             MSE Loss
                    |
                    v
           Backpropagation
                    |
                    v
          Updated U-Net Weights


                 INFERENCE PIPELINE
                 ==================

             Text Prompt
                  |
                  v
             CLIP Encoder
                  |
                  v
          Text Embeddings
                  |
                  v
          Random Gaussian Noise
                  |
                  v
             DDIM Sampler
                  |
             MiniUNetV2
                  |
           CFG Noise Prediction
                  |
                  v
           Denoised Latent
                  |
                  v
              VAE Decoder
                  |
                  v
          Generated Pokémon
```

---

## MiniUNetV2 Architecture

The central component is `MiniUNetV2`, a custom approximately **45-million-parameter** denoising network.

It follows the hierarchical encoder-decoder structure used in Stable Diffusion-style U-Nets.

### 1. Three-Level Encoder-Decoder Hierarchy

The network progressively reduces spatial resolution while increasing feature channels.

| Stage | Spatial Resolution | Channels |
|:---|:---:|:---:|
| Initial Encoder | 32 × 32 | 128 |
| Intermediate Encoder | 16 × 16 | 256 |
| Bottleneck | 8 × 8 | 512 |
| Decoder | 16 × 16 | 256 |
| Final Decoder | 32 × 32 | 128 |

Skip connections transfer high-resolution spatial information from the encoder to the decoder, helping preserve structural details during reconstruction.

### 2. Residual Blocks

Each `ResBlock` uses:

- Group Normalization (8 groups).
- SiLU activation.
- 3×3 convolutions.
- Projected sinusoidal timestep embeddings.
- Residual connections.

The timestep embedding is processed through a two-layer MLP and injected into the feature-processing blocks.

This allows the U-Net to adapt its denoising behavior according to the current noise level.

### 3. Spatial Transformer Blocks

Full `SpatialTransformer` blocks are placed at the 16×16 and 8×8 resolutions.

They combine three important mechanisms:

**Self-Attention**

Captures global spatial relationships between image features.

**Cross-Attention**

Allows image features to interact with CLIP text embeddings, enabling text-conditioned generation.

**Feed-Forward Network**

Uses GELU-based transformations to improve feature representation.

Together, these mechanisms help the network learn both spatial coherence and semantic alignment.

### 4. Memory-Efficient Attention

The implementation uses:

```python
torch.nn.functional.scaled_dot_product_attention
```

This allows PyTorch to select an optimized attention backend where supported, reducing attention memory overhead.

---

## Key Implementation Details

### 1. Offline Latent and Text Caching

Script: `01_cache_latents.py`

Repeatedly running the VAE encoder and CLIP text encoder during every training iteration would introduce unnecessary computational overhead.

Instead, the project precomputes and stores:

- VAE latent representations.
- CLIP text embeddings.
- Horizontally flipped image-caption pairs.

The dataset contains approximately 833 original images, expanded to **1,666 image-caption pairs** through horizontal flipping.

The VAE latents are scaled by `0.18215`, following the Stable Diffusion convention.

All cached representations are stored in:

```text
pokemon_cache.pt
```

This eliminates repeated VAE and CLIP forward passes during U-Net training.

### 2. Native BF16 Mixed Precision

Training uses:

```python
torch.amp.autocast(
    "cuda",
    dtype=torch.bfloat16
)
```

BF16 provides a wider exponent range than FP16, helping reduce numerical instability during mixed-precision training.

The target hardware is the NVIDIA RTX 5060 based on the Blackwell architecture (`sm_120`).

### 3. Diffusion Noise Schedule

The model uses a scaled linear beta schedule:

| Parameter | Value |
|:---|:---|
| Total timesteps | 1000 |
| Starting beta | 0.00085 |
| Ending beta | 0.012 |
| Schedule | Scaled linear |

This follows the commonly used Stable Diffusion noise-scheduling convention.

### 4. Classifier-Free Guidance (CFG)

During training, text conditioning is randomly dropped with a probability of 10%.

This enables the model to learn both conditional and unconditional noise predictions.

During inference, CFG combines the two predictions:

\[
\hat{\epsilon}_{CFG}
=
\epsilon_{\text{uncond}}
+
s(\epsilon_{\text{cond}}-\epsilon_{\text{uncond}})
\]

Where:

- \(\epsilon_{\text{uncond}}\): Unconditional noise prediction.
- \(\epsilon_{\text{cond}}\): Text-conditioned noise prediction.
- \(s\): Guidance scale.

A higher guidance scale generally encourages stronger prompt adherence, although excessive guidance can reduce visual diversity or introduce artifacts.

### 5. DDIM Sampling

The project implements a deterministic DDIM sampler with:

\[
\eta = 0
\]

Unlike conventional ancestral DDPM sampling, deterministic DDIM sampling allows the reverse diffusion trajectory to be followed without injecting additional stochastic noise at each sampling step.

The implementation supports:

- Reduced inference timestep schedules.
- Conditional and unconditional predictions.
- Classifier-Free Guidance.
- Latent-space denoising.
- VAE-based image decoding.

The default showcase configuration uses 50 DDIM steps.

### 6. Optimization and Training Stability

| Configuration | Value |
|:---|:---|
| Optimizer | AdamW |
| Learning rate | 2e-4 |
| Weight decay | 1e-2 |
| LR Scheduler | Cosine |
| Warmup | 500 steps |
| Gradient clipping | 1.0 |
| EMA decay | 0.999 |
| Mixed precision | BF16 |

Exponential Moving Average (EMA) weights provide a smoothed version of the model parameters and are used for image generation.

### 7. Hugging Face ZeroGPU Deployment

Script: `app.py`

The Gradio application provides an interactive interface for text-to-image generation.

The deployment:

- Downloads the trained EMA checkpoint from a GitHub Release.
- Loads model weights onto CPU during initialization.
- Moves model tensors to CUDA during GPU allocation.
- Uses `@spaces.GPU(duration=30)` for GPU execution.
- Runs DDIM inference with configurable generation parameters.

**Live application:** [Mini-SD Pokémon](https://huggingface.co/spaces/pr007p/POKEMON_STABLE_DIFF)

---

## Repository Structure

```text
POKEMON-STABLE-DIFF/
│
├── 01_cache_latents.py
│   └── Offline VAE + CLIP embedding cache
│
├── train_unet.py
│   └── Baseline MiniUNet V1 architecture and training
│
├── train_unet_v2.py
│   └── MiniUNetV2 architecture, BF16 training and EMA
│
├── 03_sample_ddim.py
│   └── Standalone DDIM image generation script
│
├── app.py
│   └── Gradio dashboard and Hugging Face ZeroGPU deployment
│
├── generated_pokemon.png
│   └── Generated image showcase
│
├── pokemon_cache.pt
│   └── Cached VAE latents and CLIP embeddings
│
├── requirements.txt
│   └── Python dependencies
│
└── samples/
    ├── epoch_0001.png
    ├── epoch_0100.png
    ├── epoch_0200.png
    ├── epoch_0300.png
    ├── epoch_0400.png
    ├── epoch_0500.png
    ├── epoch_0600.png
    ├── epoch_0700.png
    └── epoch_0800.png
```

---

## Installation and Quickstart

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support
- Recommended: NVIDIA RTX 50-series GPU with 8 GB VRAM
- PyTorch 2.7+
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/patelpranay600-spec/POKEMON-STABLE-DIFF.git

cd POKEMON-STABLE-DIFF
```

### 2. Set Up the Environment

Install PyTorch with CUDA 12.8 support:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

### 3. Run the Interactive Dashboard

```bash
python app.py
```

The application automatically downloads the trained EMA checkpoint from the configured GitHub Release when required.

### 4. Generate Images Using the CLI

```bash
python 03_sample_ddim.py
```

### 5. Train the Model From Scratch

First, generate the cached representations:

```bash
python 01_cache_latents.py
```

Then start training:

```bash
python train_unet_v2.py
```

The training script runs the MiniUNetV2 training loop and generates sample grids to monitor the model's progress.

---

## Best Prompts to Try

Since the model was trained on BLIP-generated captions, descriptive cartoon-style prompts produce the most consistent results.

**Recommended inference configuration:**

| Parameter | Recommended Value |
|:---|:---|
| CFG Scale | 5.0–6.0 |
| DDIM Steps | 50 |
| Seed | 42 (for reproducibility) |

### Example Prompts

```text
a drawing of a green pokemon with red eyes

a drawing of a blue dragon with red eyes

a red and white ball with an angry look on its face

a cartoon character with a potted plant on his head

a drawing of a star with a jewel in the center

a red fish with a gold crown on its head

a drawing of an owl with a crown on its head

a cartoon pikachu with big eyes and big ears
```

---

## Hardware and Performance

The model was developed and trained using a single consumer GPU rather than a multi-GPU training environment.

| Hardware / Configuration | Specification |
|:---|:---|
| GPU | NVIDIA RTX 5060 Laptop GPU |
| VRAM | 8 GB |
| Precision | BF16 |
| Framework | PyTorch 2.7+ |
| U-Net Parameters | ~45M |
| Training Epochs | 800 |
| Diffusion Timesteps | 1000 |
| Default Sampling Steps | 50 |
| Image Resolution | 256 × 256 |

Offline caching keeps the training process lightweight, with observed peak training VRAM usage of approximately 3.5–4.5 GB.

---

## Limitations and Future Work

Mini-SD Pokémon is an experimental, resource-constrained implementation rather than a production-scale text-to-image model.

### Current Limitations

**1. Dataset Scale**

The training dataset contains approximately 833 unique Pokémon images.

This is sufficient to learn recognizable visual styles, color palettes, and basic shapes, but limits the model's ability to generalize to complex and previously unseen anatomical combinations.

**2. Limited Semantic Generalization**

The model performs best on prompts resembling its training caption distribution. Highly compositional prompts and abstract descriptions may produce inconsistent results.

**3. Resolution**

The current pipeline operates at 256×256 resolution. Fine-grained details and complex textures remain limited.

### Planned Improvements

- **Min-SNR-γ Loss Weighting:** Experiment with timestep-dependent loss weighting to improve training efficiency and convergence.
- **Data Augmentation:** Explore random crops and color jitter during latent caching.
- **Dataset Scaling:** Train on larger and more diverse datasets, such as Anime Faces or CelebA-HQ, where licensing and dataset suitability permit.
- **Architecture Improvements:** Explore alternative attention mechanisms and more efficient transformer blocks.
- **Sampling Optimization:** Investigate faster inference schedules and improved numerical solvers.
- **Resolution Scaling:** Experiment with higher-resolution latent representations and corresponding changes to the denoising architecture.

---

## Acknowledgements

This project builds upon several foundational open-source technologies and research contributions:

- [PyTorch](https://pytorch.org/) — Deep learning framework.
- [Stable Diffusion VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse) — Pretrained latent-space encoder and decoder.
- [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) — Text encoder.
- [Pokémon BLIP Captions Dataset](https://huggingface.co/datasets/reach-vb/pokemon-blip-captions) — Training data.
- [Hugging Face Spaces](https://huggingface.co/spaces) — Interactive deployment.
- [Gradio](https://www.gradio.app/) — User interface.

---

## Author

**Pranay Patel**

Engineering Student | Deep Learning & Generative AI Enthusiast

GitHub: [@patelpranay600-spec](https://github.com/patelpranay600-spec)

Project Repository: [POKEMON-STABLE-DIFF](https://github.com/patelpranay600-spec/POKEMON-STABLE-DIFF)

Live Demo: [Mini-SD Pokémon](https://huggingface.co/spaces/pr007p/POKEMON_STABLE_DIFF)

---

*Built from scratch, trained on a consumer GPU, and driven by curiosity about how diffusion models actually work.*

