# CLIP-Retinex

**Zero-Shot Low-Light Image Enhancement via CLIP-Guided Retinex Decomposition**

A training-free, zero-shot method that combines CLIP semantic priors with Retinex physical constraints for low-light image enhancement. Each image is independently optimized via Test-Time Optimization (TTO).

## Method Overview

```
Input (low-light) → DecompositionNet → Reflectance R + Illumination L
                                              ↓
                                    Enhanced = R × L_adjusted
                                              ↓
                              CLIP Loss + Retinex Loss + Smoothness Loss
```

## Quick Start

```bash
# Enhance a single image
python scripts/enhance_single.py --input path/to/low.png --output results/

# Evaluate on LOLv1
python scripts/evaluate.py --dataset LOLv1 --data_dir data/LOLv1/Test/
```

## Requirements

```
torch >= 1.12
torchvision
open_clip_torch
Pillow
numpy
pyyaml
lpips  # for evaluation
```
