"""
Training Script for Constraint-Aware SGDiff
============================================

This script fine-tunes SGDiff to understand constraint tokens.

Training Strategy:
------------------
1. Load pretrained SGDiff checkpoint (VQ-VAE, CGIP, UNet)
2. Replace CGIPModel with ConstraintAwareCGIP
3. Freeze most weights, keeping only:
   - ConstraintEncoder (new, random init)
   - Constraint projection layer (new, random init)
   - UNet cross-attention layers (to_k, to_v projections)
4. Train on COCO with derived constraints

The key insight is that we're teaching the model:
"When you see constraint tokens like 'count_exact: chair=3',
 generate images that satisfy this constraint."

Usage:
------
    # Basic training
    python -m project.scripts.train \\
        --base project/configs/config_coco_constraints.yaml \\
        -t --gpus 0,
    
    # With pretrained SGDiff checkpoint
    python -m project.scripts.train \\
        --base project/configs/config_coco_constraints.yaml \\
        -t --gpus 0, \\
        --pretrained_sgdiff path/to/sgdiff.ckpt
    
    # Resume training
    python -m project.scripts.train \\
        --base project/configs/config_coco_constraints.yaml \\
        -t --gpus 0, \\
        --resume logs_constraints/2024-01-01T00-00-00/

Requirements:
-------------
- COCO dataset in ./datasets/coco/
- Pretrained VQ-VAE in pretrained/vq-f8-model.ckpt
- Pretrained CGIP in pretrained/sip_coco.pt
- (Optional) Pretrained SGDiff checkpoint
"""

import argparse
import os
import sys
import datetime
import glob
from typing import List

import torch
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, Callback
from omegaconf import OmegaConf

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ldm.util import instantiate_from_config


# =============================================================================
# Argument Parser
# =============================================================================

def get_parser():
    """Create argument parser for training script."""
    parser = argparse.ArgumentParser(
        description="Train constraint-aware SGDiff"
    )
    
    # Config files
    parser.add_argument(
        "-b", "--base",
        nargs="*",
        default=[],
        help="Paths to config files (merged left-to-right)"
    )
    
    # Training control
    parser.add_argument(
        "-t", "--train",
        action="store_true",
        help="Run training"
    )
    parser.add_argument(
        "-r", "--resume",
        type=str,
        default="",
        help="Resume from checkpoint directory or file"
    )
    
    # Hardware
    parser.add_argument(
        "--gpus",
        type=str,
        default="0,",
        help="GPU IDs to use (e.g., '0,' or '0,1,')"
    )
    
    # Reproducibility
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    
    # Logging
    parser.add_argument(
        "--logdir",
        type=str,
        default="logs_constraints",
        help="Directory for logs and checkpoints"
    )
    parser.add_argument(
        "--name",
        type=str,
        default="",
        help="Experiment name (appended to timestamp)"
    )
    
    # Model initialization
    parser.add_argument(
        "--pretrained_sgdiff",
        type=str,
        default=None,
        help="Path to pretrained SGDiff checkpoint"
    )
    
    # Training hyperparameters (can override config)
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=100,
        help="Maximum training epochs"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (overrides config if set)"
    )
    
    return parser


# =============================================================================
# Freezing Logic
# =============================================================================

def freeze_model_except_constraints_and_crossattn(model) -> None:
    """
    Freeze all parameters except constraint-related and cross-attention layers.
    
    What gets frozen:
    - VQ-VAE (first_stage_model): Pretrained image encoder/decoder
    - CGIP (cond_stage_model.cgip): Pretrained graph encoder
    - UNet ResBlocks, Downsampling, Upsampling: Pretrained diffusion backbone
    
    What stays trainable:
    - ConstraintEncoder: New module, needs training from scratch
    - Constraint projection: New layer, needs training
    - UNet cross-attention to_k, to_v: Need to learn to attend to constraint tokens
    
    Args:
        model: The LatentDiffusion model
    """
    print("\n" + "="*60)
    print("FREEZING MODEL PARAMETERS")
    print("="*60)
    
    # =========================================================================
    # Step 1: Freeze everything
    # =========================================================================
    for param in model.parameters():
        param.requires_grad = False
    print("Froze all parameters")
    
    # =========================================================================
    # Step 2: Unfreeze ConstraintEncoder
    # =========================================================================
    if hasattr(model, 'cond_stage_model'):
        cond_model = model.cond_stage_model
        
        # Unfreeze constraint encoder
        if hasattr(cond_model, 'constraint_encoder'):
            for param in cond_model.constraint_encoder.parameters():
                param.requires_grad = True
            encoder_params = sum(p.numel() for p in cond_model.constraint_encoder.parameters())
            print(f"Unfroze: cond_stage_model.constraint_encoder ({encoder_params:,} params)")
        
        # Unfreeze constraint projection
        if hasattr(cond_model, 'constraint_projection'):
            for param in cond_model.constraint_projection.parameters():
                param.requires_grad = True
            proj_params = sum(p.numel() for p in cond_model.constraint_projection.parameters())
            print(f"Unfroze: cond_stage_model.constraint_projection ({proj_params:,} params)")
    
    # =========================================================================
    # Step 3: Unfreeze UNet cross-attention layers
    # =========================================================================
    # The UNet has SpatialTransformer blocks with BasicTransformerBlock inside
    # Each BasicTransformerBlock has:
    #   - attn1: self-attention (we keep frozen)
    #   - attn2: cross-attention (we unfreeze to_k, to_v)
    # We unfreeze to_k and to_v so the model learns to attend to constraint tokens
    
    crossattn_params = 0
    if hasattr(model, 'model') and hasattr(model.model, 'diffusion_model'):
        unet = model.model.diffusion_model
        
        for name, module in unet.named_modules():
            # Look for cross-attention layers (attn2 in BasicTransformerBlock)
            if 'attn2' in name:
                for param_name, param in module.named_parameters():
                    # Unfreeze key and value projections
                    # These map context (graph + constraints) to K and V
                    if 'to_k' in param_name or 'to_v' in param_name:
                        param.requires_grad = True
                        crossattn_params += param.numel()
        
        print(f"Unfroze: UNet cross-attention to_k, to_v ({crossattn_params:,} params)")
    
    # =========================================================================
    # Step 4: Print summary
    # =========================================================================
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    
    print("-"*60)
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,} ({100*trainable/total:.2f}%)")
    print("="*60 + "\n")


# =============================================================================
# Custom Callbacks
# =============================================================================

class ConstraintTrainingCallback(Callback):
    """
    Callback for constraint-aware training.
    
    Logs constraint-related metrics and handles any special logic.
    """
    
    def on_train_start(self, trainer, pl_module):
        """Called at the start of training."""
        print("\n[ConstraintTrainingCallback] Training started")
        
        # Log model info
        if hasattr(pl_module, 'cond_stage_model'):
            if hasattr(pl_module.cond_stage_model, 'print_parameter_stats'):
                pl_module.cond_stage_model.print_parameter_stats()
    
    def on_train_epoch_end(self, trainer, pl_module):
        """Called at the end of each training epoch."""
        epoch = trainer.current_epoch
        if epoch % 10 == 0:
            print(f"\n[ConstraintTrainingCallback] Completed epoch {epoch}")


# =============================================================================
# Main Training Function
# =============================================================================

def main():
    """Main training function."""
    # =========================================================================
    # Parse arguments
    # =========================================================================
    parser = get_parser()
    parser = Trainer.add_argparse_args(parser)
    opt, unknown = parser.parse_known_args()
    
    # Set seed for reproducibility
    seed_everything(opt.seed)
    
    # =========================================================================
    # Load and merge configs
    # =========================================================================
    if not opt.base:
        raise ValueError("Must specify at least one config file with --base")
    
    configs = [OmegaConf.load(cfg) for cfg in opt.base]
    cli = OmegaConf.from_dotlist(unknown)
    config = OmegaConf.merge(*configs, cli)
    
    # Override learning rate if specified
    if opt.lr is not None:
        config.model.base_learning_rate = opt.lr
    
    # =========================================================================
    # Setup logging directory
    # =========================================================================
    now = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    name_suffix = f"_{opt.name}" if opt.name else ""
    logdir = os.path.join(opt.logdir, now + name_suffix)
    ckptdir = os.path.join(logdir, "checkpoints")
    
    os.makedirs(logdir, exist_ok=True)
    os.makedirs(ckptdir, exist_ok=True)
    
    print(f"\n[Training] Log directory: {logdir}")
    
    # Save config
    config_path = os.path.join(logdir, "config.yaml")
    OmegaConf.save(config, config_path)
    print(f"[Training] Saved config to: {config_path}")
    
    # =========================================================================
    # Instantiate model
    # =========================================================================
    print("\n[Training] Instantiating model...")
    model = instantiate_from_config(config.model)
    
    # =========================================================================
    # Load pretrained SGDiff weights (optional)
    # =========================================================================
    if opt.pretrained_sgdiff and os.path.exists(opt.pretrained_sgdiff):
        print(f"\n[Training] Loading pretrained SGDiff from: {opt.pretrained_sgdiff}")
        
        sd = torch.load(opt.pretrained_sgdiff, map_location="cpu")
        if "state_dict" in sd:
            sd = sd["state_dict"]
        
        # Load with strict=False since we have new constraint encoder params
        missing, unexpected = model.load_state_dict(sd, strict=False)
        
        print(f"[Training] Loaded with {len(missing)} missing and {len(unexpected)} unexpected keys")
        
        # Log some details about what's missing (should be constraint-related)
        if missing:
            constraint_missing = [k for k in missing if 'constraint' in k]
            other_missing = [k for k in missing if 'constraint' not in k]
            print(f"[Training] Missing constraint-related keys: {len(constraint_missing)}")
            if other_missing:
                print(f"[Training] WARNING: Missing non-constraint keys: {other_missing[:5]}...")
    
    # =========================================================================
    # Freeze appropriate layers
    # =========================================================================
    freeze_model_except_constraints_and_crossattn(model)
    
    # =========================================================================
    # Setup data
    # =========================================================================
    print("\n[Training] Setting up data...")
    data = instantiate_from_config(config.data)
    data.prepare_data()
    data.setup()
    
    print("\n[Training] Dataset info:")
    for split_name, dataset in data.datasets.items():
        print(f"  {split_name}: {len(dataset)} samples")
    
    # =========================================================================
    # Set learning rate
    # =========================================================================
    model.learning_rate = config.model.base_learning_rate
    print(f"\n[Training] Learning rate: {model.learning_rate}")
    
    # =========================================================================
    # Setup callbacks
    # =========================================================================
    callbacks = [
        # Save checkpoints
        ModelCheckpoint(
            dirpath=ckptdir,
            filename="{epoch:04d}",
            save_last=True,
            save_top_k=3,
            monitor="val/loss_simple_ema",
            mode="min",
            verbose=True
        ),
        # Log learning rate
        LearningRateMonitor(logging_interval="step"),
        # Custom constraint training callback
        ConstraintTrainingCallback(),
    ]
    
    # =========================================================================
    # Setup trainer
    # =========================================================================
    trainer_kwargs = {
        'gpus': opt.gpus,
        'max_epochs': opt.max_epochs,
        'callbacks': callbacks,
        'default_root_dir': logdir,
    }
    
    # Add accumulate_grad_batches from config if present
    if 'lightning' in config and 'trainer' in config.lightning:
        if 'accumulate_grad_batches' in config.lightning.trainer:
            trainer_kwargs['accumulate_grad_batches'] = config.lightning.trainer.accumulate_grad_batches
    
    trainer = Trainer(**trainer_kwargs)
    
    # =========================================================================
    # Run training
    # =========================================================================
    if opt.train:
        print("\n" + "="*60)
        print("STARTING TRAINING")
        print("="*60 + "\n")
        
        trainer.fit(model, data)
        
        print("\n" + "="*60)
        print("TRAINING COMPLETE")
        print("="*60)
        print(f"Checkpoints saved to: {ckptdir}")


if __name__ == "__main__":
    main()
