# Constraint-Aware SGDiff

This extension adds **text-to-image generation with explicit constraints** to SGDiff.

**Default dataset: Visual Genome (VG)**

## Overview

The pipeline works as follows:

```
Text Prompt ("Three red chairs around a table")
    │
    ▼
┌─────────────────────────────────────┐
│  Text Parser (LLM or Rule-based)    │
│  Extracts: objects, constraints     │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Scene Program                      │
│  - objects: [chair, chair, chair,   │
│              table]                 │
│  - constraints: [count_exact(chair, │
│                  3)]                │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  ConstraintAwareCGIP                │
│  - CGIP: graph → tokens             │
│  - ConstraintEncoder: constraints   │
│    → tokens                         │
│  - Concatenate all tokens           │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  UNet (Diffusion)                   │
│  Cross-attention to all tokens      │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  VQ-VAE Decoder                     │
│  Latent → Image                     │
└─────────────────────────────────────┘
    │
    ▼
Generated Image
```

## Directory Structure

```
project/
├── __init__.py                 # Package init
├── README.md                   # This file
├── configs/
│   ├── config_vg_constraints.yaml    # Training config (Visual Genome) - DEFAULT
│   └── config_coco_constraints.yaml  # Training config (COCO) - alternative
├── data/
│   ├── __init__.py
│   ├── scene_program.py        # Program, Constraint dataclasses
│   ├── constraint_utils.py     # Derive constraints from GT
│   ├── vg_with_constraints.py  # VG dataset wrapper (default)
│   ├── coco_with_constraints.py # COCO dataset wrapper (alternative)
│   └── datamodule.py           # PyTorch Lightning DataModule
├── models/
│   ├── __init__.py
│   ├── constraint_encoder.py   # Encodes constraints → tokens
│   └── constraint_aware_cgip.py # Wrapper: CGIP + ConstraintEncoder
└── scripts/
    ├── __init__.py
    ├── train.py                # Training script
    └── sample.py               # Inference script
```

## Requirements

Before training, ensure you have:

1. **Visual Genome Dataset**:
   ```
   datasets/vg/
   ├── images/              # VG images
   ├── vocab.json           # Object and predicate vocabulary
   ├── train.h5             # Training split (precomputed graphs)
   └── val.h5               # Validation split (precomputed graphs)
   ```
   
   Download from the SGDiff repository or Visual Genome website.

2. **Pretrained Models**:
   ```
   pretrained/
   ├── vq-f8-model.ckpt    # VQ-VAE (download from LDM repo)
   └── sip_vg.pt           # CGIP for VG (download from SGDiff repo)
   ```

3. **Optional**: Pretrained SGDiff checkpoint for initialization

## Training

### Basic Training

```bash
python -m project.scripts.train \
    --base project/configs/config_vg_constraints.yaml \
    -t --gpus 0,
```

### With Pretrained SGDiff

```bash
python -m project.scripts.train \
    --base project/configs/config_vg_constraints.yaml \
    -t --gpus 0, \
    --pretrained_sgdiff path/to/sgdiff_vg.ckpt
```

### Training Options

| Argument | Description | Default |
|----------|-------------|---------|
| `--base` | Config file(s) | Required |
| `-t, --train` | Enable training | False |
| `--gpus` | GPU IDs | "0," |
| `--max_epochs` | Max epochs | 100 |
| `--lr` | Learning rate | From config |
| `--pretrained_sgdiff` | Pretrained checkpoint | None |
| `--logdir` | Log directory | "logs_constraints" |
| `--seed` | Random seed | 42 |

### What Gets Trained

The training script freezes most of the model and only trains:

1. **ConstraintEncoder** (~3M params): New module, random init
2. **Constraint projection** (~788K params): New layer
3. **UNet cross-attention to_k, to_v** (~8M params): Learn to attend to constraints

Total trainable: ~12M params out of ~800M+ total (~1.5%)

## Inference

### Basic Sampling

```bash
python -m project.scripts.sample \
    --prompt "A man riding a horse" \
    --checkpoint logs_constraints/TIMESTAMP/checkpoints/last.ckpt \
    --config project/configs/config_vg_constraints.yaml \
    --vocab ./datasets/vg/vocab.json \
    --output output.png
```

### Sampling Options

| Argument | Description | Default |
|----------|-------------|---------|
| `--prompt` | Text prompt | Required |
| `--checkpoint` | Trained checkpoint | Required |
| `--config` | Config file | Required |
| `--vocab` | Path to vocab.json | None (uses demo) |
| `--output` | Output image path | "output.png" |
| `--ddim_steps` | Sampling steps | 50 |
| `--scale` | Guidance scale | 1.0 |
| `--seed` | Random seed | None |

## Constraint Types

The following constraint types are supported:

| Type | Description | Example |
|------|-------------|---------|
| `count_exact` | Exactly N objects | "exactly 3 chairs" |
| `count_min` | At least N objects | "at least 2 dogs" |
| `count_max` | At most N objects | "at most 5 people" |
| `exists` | Object must exist | "there is a table" |
| `not_exists` | Object must not exist | "no cars" |

## Architecture Details

### ConstraintEncoder

```
Input: (type, target, value) per constraint
    │
    ├── type → Embedding(6, 512)
    ├── target → Embedding(179, 512)   # VG has 179 object categories
    └── value → MLP(1 → 32 → 512)
    │
    ▼
Concatenate → [1536]
    │
    ▼
Fusion MLP → [512]
    │
    ▼
LayerNorm → [512]
```

### ConstraintAwareCGIP

```
Input: (graph_tensors, constraint_tensors)
    │
    ├── graph_tensors → CGIP → [B, N_rel, 1536]
    │                        → [B, 512] (global)
    │
    └── constraint_tensors → ConstraintEncoder → [B, N_con, 512]
                                              → Projection → [B, N_con, 1536]
    │
    ▼
Concatenate → c_local: [B, N_rel + N_con, 1536]
           → c_global: [B, 512]
```

## Extending the Text Parser

The current text parser is rule-based. To use an LLM:

1. Edit `project/scripts/sample.py`
2. Replace `parse_text_to_program()` with an LLM call
3. Have the LLM output JSON matching the `Program` schema:

```json
{
  "objects": [
    {"name": "chair", "attributes": ["red"]},
    {"name": "chair", "attributes": ["red"]},
    {"name": "table", "attributes": ["wooden"]}
  ],
  "relations": [
    {"subject_idx": 0, "predicate": "left of", "object_idx": 2}
  ],
  "constraints": [
    {"type": "count_exact", "target": "chair", "value": 2}
  ]
}
```

## Troubleshooting

### CUDA Out of Memory
- Reduce `batch_size` in config
- Increase `accumulate_grad_batches` to maintain effective batch size

### Missing Keys When Loading Checkpoint
- Expected: constraint-related keys will be missing from pretrained SGDiff
- The script handles this with `strict=False`

### Poor Generation Quality
- Train for more epochs
- Ensure pretrained models are loaded correctly
- Check that constraints align with objects in the graph

## Citation

If you use this code, please cite the original SGDiff paper:

```bibtex
@article{yang2022diffusionsg,
  title={Diffusion-based scene graph to image generation with masked contrastive pre-training},
  author={Yang, Ling and Huang, Zhilin and Song, Yang and Hong, Shenda and Li, Guohao and Zhang, Wentao and Cui, Bin and Ghanem, Bernard and Yang, Ming-Hsuan},
  journal={arXiv preprint arXiv:2211.11138},
  year={2022}
}
```
