"""
Constraint-Aware CGIP Wrapper
=============================

This module wraps the pretrained CGIPModel (Graph Neural Network encoder)
with our new ConstraintEncoder to produce combined conditioning for the
diffusion model.

Architecture Overview:
----------------------

    Input: (image, objs, boxes, triples, obj_to_img, triple_to_img,
            constraint_types, constraint_targets, constraint_values)
                                    │
                ┌───────────────────┴───────────────────┐
                │                                       │
                ▼                                       ▼
    ┌───────────────────────┐             ┌───────────────────────┐
    │      CGIPModel        │             │   ConstraintEncoder   │
    │   (Pretrained GNN)    │             │     (Trainable)       │
    │                       │             │                       │
    │  Graph → Embeddings   │             │ Constraints → Tokens  │
    └───────────┬───────────┘             └───────────┬───────────┘
                │                                     │
                │ graph_local: [B, N_rel, D*3]        │ [B, N_con, D]
                │ graph_global: [B, D]                │
                │                                     │
                │                         ┌───────────┴───────────┐
                │                         │  Projection Layer     │
                │                         │  D → D*3              │
                │                         └───────────┬───────────┘
                │                                     │
                │                                     │ [B, N_con, D*3]
                │                                     │
                └─────────────────┬───────────────────┘
                                  │
                                  ▼
                        ┌─────────────────┐
                        │   Concatenate   │
                        │   along dim=1   │
                        └────────┬────────┘
                                 │
                                 ▼
                    c_local: [B, N_rel + N_con, D*3]
                    c_global: [B, D]

The output format matches what LatentDiffusion.get_learned_conditioning()
expects, so this can be used as a drop-in replacement for CGIPModel.

Key Design Decisions:
---------------------
1. CGIP is loaded with pretrained weights and can be frozen
2. ConstraintEncoder is randomly initialized and trained
3. Constraint tokens are projected to match CGIP's local feature dimension
4. Tokens are concatenated (not added) to preserve information
"""

import torch
import torch.nn as nn
from typing import Tuple, List, Optional

# Import the original CGIP model from SGDiff
from ldm.modules.cgip.cgip import CGIPModel

# Import our constraint encoder
from .constraint_encoder import ConstraintEncoder


class ConstraintAwareCGIP(nn.Module):
    """
    Wraps CGIPModel and ConstraintEncoder to produce combined conditioning.
    
    This module:
    1. Encodes the scene graph using pretrained CGIP
    2. Encodes constraints using trainable ConstraintEncoder
    3. Concatenates the tokens for cross-attention in the UNet
    
    The output format is compatible with LatentDiffusion, so this can
    be used as cond_stage_model in the config.
    
    Args:
        num_objs: Number of object categories (COCO: 184, VG: varies)
        num_preds: Number of predicate types (COCO: 7)
        width: Hidden dimension for CGIP's GNN layers
        layers: Number of GNN layers in CGIP
        embed_dim: Embedding dimension (typically 512)
        ckpt_path: Path to pretrained CGIP checkpoint
        ignore_keys: Keys to ignore when loading checkpoint
        max_sample_per_img: Max relationships per image for CGIP
        num_constraint_types: Number of constraint types (default 6)
        max_constraints: Max constraints per image (default 10)
    
    Example config (YAML):
        cond_stage_config:
          target: project.models.constraint_aware_cgip.ConstraintAwareCGIP
          params:
            num_objs: 184
            num_preds: 7
            layers: 5
            width: 512
            embed_dim: 512
            ckpt_path: pretrained/sip_coco.pt
            num_constraint_types: 6
            max_constraints: 10
    """
    
    def __init__(
        self,
        # CGIP parameters (must match pretrained model)
        num_objs: int,
        num_preds: int,
        width: int,
        layers: int,
        embed_dim: int,
        ckpt_path: str = None,
        ignore_keys: list = [],
        max_sample_per_img: int = 15,
        # Constraint encoder parameters
        num_constraint_types: int = 6,
        max_constraints: int = 10,
    ):
        super().__init__()
        
        # Store dimensions for later use
        self.embed_dim = embed_dim
        self.max_constraints = max_constraints
        self.num_objs = num_objs
        
        # =====================================================================
        # Initialize CGIP (Pretrained Graph Encoder)
        # =====================================================================
        # This is the original scene graph encoder from SGDiff
        # It converts (objs, boxes, triples) → (local_features, global_features)
        
        self.cgip = CGIPModel(
            num_objs=num_objs,
            num_preds=num_preds,
            width=width,
            layers=layers,
            embed_dim=embed_dim,
            ckpt_path=ckpt_path,
            ignore_keys=ignore_keys,
            max_sample_per_img=max_sample_per_img
        )
        
        # =====================================================================
        # Initialize Constraint Encoder (New, Trainable)
        # =====================================================================
        # This encodes structured constraints into embedding tokens
        
        self.constraint_encoder = ConstraintEncoder(
            num_constraint_types=num_constraint_types,
            num_objects=num_objs,
            embed_dim=embed_dim,
            max_constraints=max_constraints,
        )
        
        # =====================================================================
        # Projection Layer for Constraint Tokens
        # =====================================================================
        # CGIP's local features have dimension embed_dim * 3 (triple vectors)
        # We need to project constraint tokens to match this dimension
        # so they can be concatenated and processed uniformly
        
        self.constraint_projection = nn.Linear(embed_dim, embed_dim * 3)
        
        # Initialize projection
        nn.init.xavier_uniform_(self.constraint_projection.weight)
        nn.init.zeros_(self.constraint_projection.bias)
        
        # Log initialization
        print(f"[ConstraintAwareCGIP] Initialized with:")
        print(f"  - CGIP: {num_objs} objects, {num_preds} predicates, {layers} layers")
        print(f"  - ConstraintEncoder: {num_constraint_types} types, {max_constraints} max constraints")
        print(f"  - Embed dim: {embed_dim}, Local feature dim: {embed_dim * 3}")
    
    def encode_graph_local_global(
        self,
        graph_with_constraints: Tuple
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode graph and constraints into local and global features.
        
        This method matches the interface of CGIPModel.encode_graph_local_global()
        so it can be used as a drop-in replacement in LatentDiffusion.
        
        Args:
            graph_with_constraints: Tuple containing:
                - image: [B, 3, H, W] batch of images
                - objs: [total_O] object category IDs
                - boxes: [total_O, 4] bounding boxes
                - triples: [total_T, 3] relation triples [subj, pred, obj]
                - obj_to_img: [total_O] maps objects to image indices
                - triple_to_img: [total_T] maps triples to image indices
                - constraint_types: [B, max_constraints] constraint type indices
                - constraint_targets: [B, max_constraints] target object indices
                - constraint_values: [B, max_constraints] constraint values
                
                If only 6 elements provided (no constraints), uses zero constraints.
        
        Returns:
            c_local: [B, N_local + N_constraints, embed_dim * 3]
                    Concatenated local graph features and constraint tokens.
                    
            c_global: [B, embed_dim]
                     Global graph feature (unchanged from CGIP).
        
        Note:
            The constraint tokens are appended to the local features.
            The UNet's cross-attention will attend to all tokens equally.
        """
        # =====================================================================
        # Step 1: Parse input tuple
        # =====================================================================
        
        if len(graph_with_constraints) == 9:
            # Full input with constraints
            (image, objs, boxes, triples, obj_to_img, triple_to_img,
             constraint_types, constraint_targets, constraint_values) = graph_with_constraints
        elif len(graph_with_constraints) >= 6:
            # Standard SGDiff input without constraints - use zeros
            image = graph_with_constraints[0]
            objs = graph_with_constraints[1]
            boxes = graph_with_constraints[2]
            triples = graph_with_constraints[3]
            obj_to_img = graph_with_constraints[4]
            triple_to_img = graph_with_constraints[5]
            
            # Create zero constraints
            batch_size = image.shape[0]
            device = image.device
            constraint_types = torch.zeros(
                batch_size, self.max_constraints, dtype=torch.long, device=device
            )
            constraint_targets = torch.zeros(
                batch_size, self.max_constraints, dtype=torch.long, device=device
            )
            constraint_values = torch.zeros(
                batch_size, self.max_constraints, dtype=torch.float, device=device
            )
        else:
            raise ValueError(f"Expected 6 or 9 elements, got {len(graph_with_constraints)}")
        
        # =====================================================================
        # Step 2: Encode graph with CGIP
        # =====================================================================
        # CGIP takes the standard 6-element tuple
        
        graph_input = (image, objs, boxes, triples, obj_to_img, triple_to_img)
        graph_local_fea, graph_global_fea = self.cgip.encode_graph_local_global(graph_input)
        
        # graph_local_fea: [B, max_relationships_per_image, embed_dim * 3]
        #   - Each row is a triple vector: [subj_emb, pred_emb, obj_emb]
        # graph_global_fea: [B, embed_dim]
        #   - Pooled representation of entire graph
        
        # =====================================================================
        # Step 3: Encode constraints
        # =====================================================================
        
        constraint_tokens = self.constraint_encoder(
            constraint_types,
            constraint_targets,
            constraint_values
        )
        # constraint_tokens: [B, max_constraints, embed_dim]
        
        # =====================================================================
        # Step 4: Project constraint tokens to match CGIP dimension
        # =====================================================================
        # CGIP local features are embed_dim * 3, so we project constraints
        
        constraint_tokens_projected = self.constraint_projection(constraint_tokens)
        # constraint_tokens_projected: [B, max_constraints, embed_dim * 3]
        
        # =====================================================================
        # Step 5: Concatenate graph and constraint tokens
        # =====================================================================
        # The UNet's cross-attention will attend to all tokens
        
        c_local = torch.cat([graph_local_fea, constraint_tokens_projected], dim=1)
        # c_local: [B, N_graph + N_constraints, embed_dim * 3]
        
        c_global = graph_global_fea
        # c_global: [B, embed_dim] (unchanged)
        
        return c_local, c_global
    
    def forward(self, graph_with_constraints: Tuple) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass - same as encode_graph_local_global.
        
        This exists for compatibility with different calling conventions.
        """
        return self.encode_graph_local_global(graph_with_constraints)
    
    # =========================================================================
    # Utility methods for training
    # =========================================================================
    
    def freeze_cgip(self):
        """
        Freeze the pretrained CGIP weights.
        
        Call this before training to keep CGIP fixed and only
        train the ConstraintEncoder and projection layer.
        """
        for param in self.cgip.parameters():
            param.requires_grad = False
        print("[ConstraintAwareCGIP] Froze CGIP parameters")
    
    def unfreeze_cgip(self):
        """
        Unfreeze CGIP weights for full fine-tuning.
        
        Use this for stage 2 training where you want to
        fine-tune the entire model.
        """
        for param in self.cgip.parameters():
            param.requires_grad = True
        print("[ConstraintAwareCGIP] Unfroze CGIP parameters")
    
    def get_trainable_parameters(self) -> List[nn.Parameter]:
        """
        Get list of trainable parameters.
        
        Useful for creating optimizer with only trainable params.
        """
        return [p for p in self.parameters() if p.requires_grad]
    
    def print_parameter_stats(self):
        """Print parameter statistics for debugging."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        cgip_params = sum(p.numel() for p in self.cgip.parameters())
        encoder_params = sum(p.numel() for p in self.constraint_encoder.parameters())
        proj_params = sum(p.numel() for p in self.constraint_projection.parameters())
        
        print(f"[ConstraintAwareCGIP] Parameter Statistics:")
        print(f"  Total: {total:,}")
        print(f"  Trainable: {trainable:,} ({100*trainable/total:.1f}%)")
        print(f"  CGIP: {cgip_params:,}")
        print(f"  ConstraintEncoder: {encoder_params:,}")
        print(f"  Projection: {proj_params:,}")
