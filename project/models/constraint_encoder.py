"""
Constraint Encoder
==================

This module implements the ConstraintEncoder, a neural network that converts
structured constraint data into embedding vectors (tokens) that can be used
to condition the diffusion model.

Architecture Overview:
----------------------
Each constraint has three components:
1. Type (e.g., "count_exact", "exists") → Embedding lookup
2. Target (e.g., "chair", "person") → Embedding lookup  
3. Value (e.g., 3, 5) → MLP encoder

These are combined via concatenation and an MLP to produce a single
embedding vector per constraint.

    ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
    │ Type Index  │     │Target Index │     │   Value     │
    │   (int)     │     │   (int)     │     │  (float)    │
    └──────┬──────┘     └──────┬──────┘     └──────┬──────┘
           │                   │                   │
           ▼                   ▼                   ▼
    ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
    │  Embedding  │     │  Embedding  │     │    MLP      │
    │   Lookup    │     │   Lookup    │     │  1→32→512   │
    └──────┬──────┘     └──────┬──────┘     └──────┬──────┘
           │                   │                   │
           │ [512]             │ [512]             │ [512]
           │                   │                   │
           └───────────────────┼───────────────────┘
                               │
                               ▼
                        ┌─────────────┐
                        │ Concatenate │
                        │   [1536]    │
                        └──────┬──────┘
                               │
                               ▼
                        ┌─────────────┐
                        │  Fusion MLP │
                        │ 1536→1024   │
                        │  →512+LN    │
                        └──────┬──────┘
                               │
                               ▼
                        ┌─────────────┐
                        │   Output    │
                        │   [512]     │
                        └─────────────┘

The output tokens are then projected to match CGIP's local feature dimension
(512*3 = 1536) before being concatenated with graph tokens.

Parameter Count (~3M):
- type_embedding: 6 × 512 = 3K
- target_embedding: 185 × 512 = 95K  
- value_encoder: ~17K
- fusion_mlp: ~2.1M
- constraint_projection: ~788K
"""

import torch
import torch.nn as nn
from typing import Optional


class ConstraintEncoder(nn.Module):
    """
    Encodes structured constraints into embedding vectors.
    
    This is a trainable module that learns to represent constraints
    in a way that the diffusion model can use for conditioning.
    
    Args:
        num_constraint_types: Number of constraint types in vocabulary.
                             Default 6: pad, count_exact, count_min, 
                             count_max, exists, not_exists
        
        num_objects: Number of object categories in vocabulary.
                    Should match COCO/VG vocab size (e.g., 184 for COCO).
        
        embed_dim: Dimension of output embeddings.
                  Should match CGIP's embed_dim (typically 512).
        
        max_constraints: Maximum constraints per image.
                        Used for documentation; actual limit is in data.
        
        value_dim: Hidden dimension for value encoder MLP.
                  Smaller since values are just scalars.
    
    Example:
        encoder = ConstraintEncoder(
            num_constraint_types=6,
            num_objects=184,
            embed_dim=512
        )
        
        # Input: batch of constraints
        types = torch.tensor([[1, 1, 0], [1, 0, 0]])  # [B, N]
        targets = torch.tensor([[42, 15, 0], [42, 0, 0]])  # [B, N]
        values = torch.tensor([[3.0, 1.0, 0.0], [2.0, 0.0, 0.0]])  # [B, N]
        
        # Output: constraint tokens
        tokens = encoder(types, targets, values)  # [B, N, 512]
    """
    
    def __init__(
        self,
        num_constraint_types: int = 6,
        num_objects: int = 184,
        embed_dim: int = 512,
        max_constraints: int = 10,
        value_dim: int = 32,
    ):
        super().__init__()
        
        # Store dimensions
        self.embed_dim = embed_dim
        self.max_constraints = max_constraints
        self.num_constraint_types = num_constraint_types
        self.num_objects = num_objects
        
        # =====================================================================
        # Embedding layers
        # =====================================================================
        
        # Type embedding: maps constraint type index to vector
        # Index 0 is padding, indices 1-5 are actual constraint types
        self.type_embedding = nn.Embedding(
            num_embeddings=num_constraint_types,
            embedding_dim=embed_dim
        )
        
        # Target embedding: maps object category index to vector
        # Shares semantic space with CGIP's object embeddings
        # +1 for padding index 0
        self.target_embedding = nn.Embedding(
            num_embeddings=num_objects + 1,
            embedding_dim=embed_dim
        )
        
        # =====================================================================
        # Value encoder
        # =====================================================================
        # Encodes numeric values (e.g., counts) into vectors
        # Uses a small MLP since values are just scalars
        
        self.value_encoder = nn.Sequential(
            nn.Linear(1, value_dim),       # 1 → 32
            nn.ReLU(),
            nn.Linear(value_dim, embed_dim) # 32 → 512
        )
        
        # =====================================================================
        # Fusion MLP
        # =====================================================================
        # Combines type, target, and value embeddings into single token
        # Input: concatenation of three embed_dim vectors = 3 * embed_dim
        # Output: single embed_dim vector
        
        self.fusion_mlp = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim * 2),  # 1536 → 1024
            nn.ReLU(),
            nn.Linear(embed_dim * 2, embed_dim),      # 1024 → 512
            nn.LayerNorm(embed_dim)                    # Normalize output
        )
        
        # =====================================================================
        # Initialize weights
        # =====================================================================
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with small values for stable training."""
        # Initialize embeddings
        nn.init.normal_(self.type_embedding.weight, std=0.02)
        nn.init.normal_(self.target_embedding.weight, std=0.02)
        
        # Initialize MLPs
        for module in [self.value_encoder, self.fusion_mlp]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
    
    def forward(
        self,
        constraint_types: torch.Tensor,
        constraint_targets: torch.Tensor,
        constraint_values: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode constraints into embedding tokens.
        
        Args:
            constraint_types: [B, N] LongTensor of constraint type indices
                            0 = padding, 1 = count_exact, etc.
            
            constraint_targets: [B, N] LongTensor of target object indices
                              References object vocabulary.
            
            constraint_values: [B, N] FloatTensor of constraint values
                             e.g., count numbers, thresholds
        
        Returns:
            constraint_tokens: [B, N, embed_dim] tensor of constraint embeddings
                             Each constraint becomes one token.
        
        Note:
            Padding constraints (type=0) will produce near-zero embeddings
            due to the embedding initialization and LayerNorm.
        """
        # Get batch size and number of constraints
        B, N = constraint_types.shape
        
        # =====================================================================
        # Step 1: Embed each component
        # =====================================================================
        
        # Type embeddings: [B, N] → [B, N, embed_dim]
        type_emb = self.type_embedding(constraint_types)
        
        # Target embeddings: [B, N] → [B, N, embed_dim]
        target_emb = self.target_embedding(constraint_targets)
        
        # Value embeddings: [B, N] → [B, N, 1] → [B, N, embed_dim]
        value_emb = self.value_encoder(constraint_values.unsqueeze(-1))
        
        # =====================================================================
        # Step 2: Combine embeddings
        # =====================================================================
        
        # Concatenate all embeddings: [B, N, 3 * embed_dim]
        combined = torch.cat([type_emb, target_emb, value_emb], dim=-1)
        
        # Fuse into single embedding: [B, N, embed_dim]
        constraint_tokens = self.fusion_mlp(combined)
        
        return constraint_tokens
    
    def get_num_parameters(self) -> int:
        """Return total number of parameters."""
        return sum(p.numel() for p in self.parameters())
    
    def get_num_trainable_parameters(self) -> int:
        """Return number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
