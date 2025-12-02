"""
Constraint-Aware SGDiff Extension
=================================

This package extends SGDiff to support text-to-image generation via:
1. Scene programs with explicit constraints (counts, uniqueness, etc.)
2. A ConstraintEncoder that embeds constraints into conditioning tokens
3. A wrapper (ConstraintAwareCGIP) that combines graph + constraint embeddings

Pipeline:
    Text Prompt 
        → LLM/Parser → Program (objects, relations, constraints)
        → Adapter → Graph Tensors + Constraint Tensors
        → ConstraintAwareCGIP → Combined Conditioning Tokens
        → UNet (Diffusion) → Latent
        → VQ-VAE Decoder → Image

Training:
    - Use COCO dataset with derived constraints (from GT object counts)
    - Freeze: VQ-VAE, CGIP (pretrained GNN), most of UNet
    - Train: ConstraintEncoder + UNet cross-attention layers
"""
