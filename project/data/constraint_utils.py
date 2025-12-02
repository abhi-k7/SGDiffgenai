"""
Constraint Utilities
====================

This module provides utilities for:
1. Deriving constraints from ground-truth scene graphs (for training)
2. Converting constraints to tensor format (for model input)

During training, we don't have text prompts with explicit constraints.
Instead, we derive "ground truth" constraints from the actual object
annotations in COCO/VG. For example, if an image has 3 chairs, we create
a constraint: Constraint(type="count_exact", target="chair", value=3).

This allows the model to learn the mapping:
    constraint_token("3 chairs") + graph_tokens → image with 3 chairs

At inference time, we can then use LLM-generated constraints from text.
"""

import torch
from collections import Counter
from typing import List, Dict, Tuple, Optional
from .scene_program import Constraint


# =============================================================================
# Constraint Type Vocabulary
# =============================================================================

# Default mapping from constraint type strings to integer indices
# Index 0 is reserved for padding (no constraint)
DEFAULT_CONSTRAINT_TYPE_TO_IDX = {
    'pad': 0,           # Padding token for batching
    'count_exact': 1,   # Exactly N instances
    'count_min': 2,     # At least N instances
    'count_max': 3,     # At most N instances
    'exists': 4,        # Object must exist (count >= 1)
    'not_exists': 5,    # Object must not exist (count == 0)
}

NUM_CONSTRAINT_TYPES = len(DEFAULT_CONSTRAINT_TYPE_TO_IDX)


# =============================================================================
# Derive Constraints from Ground Truth
# =============================================================================

def derive_constraints_from_graph(
    objs: torch.Tensor,
    obj_to_img: torch.Tensor,
    vocab: Dict,
    batch_size: int,
    include_exists: bool = False
) -> List[List[Constraint]]:
    """
    Derive ground-truth constraints from a batch of scene graphs.
    
    For each image in the batch, we analyze the object annotations and
    create constraints that describe the scene. Currently, we derive:
    - count_exact: For each object type present, how many instances exist
    
    Args:
        objs: Tensor of shape [total_O] containing object category IDs
              for all objects across all images in the batch.
        
        obj_to_img: Tensor of shape [total_O] mapping each object to its
                   image index in the batch (0 to batch_size-1).
        
        vocab: Dictionary containing:
            - 'object_idx_to_name': Dict mapping category ID → name string
            - 'object_name_to_idx': Dict mapping name string → category ID
        
        batch_size: Number of images in the batch.
        
        include_exists: If True, also add 'exists' constraints for each
                       object type (redundant with count_exact but useful
                       for testing).
    
    Returns:
        List of length batch_size, where each element is a list of
        Constraint objects for that image.
    
    Example:
        If image 0 has objects [chair, chair, table, person], we derive:
        [
            Constraint(type="count_exact", target="chair", value=2),
            Constraint(type="count_exact", target="table", value=1),
            Constraint(type="count_exact", target="person", value=1),
        ]
    """
    # Get the special __image__ token ID - we need to exclude this from counts
    # The __image__ node is a synthetic node added to every graph
    image_token_name = '__image__'
    object_name_to_idx = vocab.get('object_name_to_idx', {})
    image_token_id = object_name_to_idx.get(image_token_name, 0)
    
    # Get reverse mapping: ID → name
    idx_to_name = vocab.get('object_idx_to_name', {})
    # Handle both dict and list formats
    if isinstance(idx_to_name, list):
        idx_to_name_dict = {i: name for i, name in enumerate(idx_to_name)}
    else:
        idx_to_name_dict = idx_to_name
    
    # Process each image in the batch
    batch_constraints = []
    
    for img_idx in range(batch_size):
        # Get all objects belonging to this image
        mask = (obj_to_img == img_idx)
        img_objs = objs[mask].tolist()
        
        # Filter out the __image__ token and any invalid IDs
        img_objs = [o for o in img_objs if o != image_token_id and o >= 0]
        
        # Count occurrences of each object type
        obj_counts = Counter(img_objs)
        
        # Create constraints for this image
        constraints = []
        
        for obj_id, count in obj_counts.items():
            # Get object name from vocabulary
            obj_name = idx_to_name_dict.get(obj_id, f"obj_{obj_id}")
            
            # Skip special tokens and placeholder names
            if obj_name in ('NONE', '__image__', 'pad', ''):
                continue
            
            # Add count_exact constraint
            constraints.append(Constraint(
                type="count_exact",
                target=obj_name,
                value=count
            ))
            
            # Optionally add exists constraint
            if include_exists:
                constraints.append(Constraint(
                    type="exists",
                    target=obj_name,
                    value=None
                ))
        
        batch_constraints.append(constraints)
    
    return batch_constraints


# =============================================================================
# Convert Constraints to Tensors
# =============================================================================

def constraints_to_tensor(
    batch_constraints: List[List[Constraint]],
    constraint_type_to_idx: Dict[str, int],
    object_name_to_idx: Dict[str, int],
    max_constraints_per_image: int = 10,
    device: Optional[torch.device] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Convert a batch of constraints to tensor format for the ConstraintEncoder.
    
    Each constraint is represented as three values:
    - type: Index of the constraint type (e.g., count_exact → 1)
    - target: Index of the target object category
    - value: Numeric value (e.g., count number)
    
    Constraints are padded to max_constraints_per_image per image.
    Padding uses index 0 for type and target, and 0.0 for value.
    
    Args:
        batch_constraints: List of constraint lists, one per image.
                          Length should equal batch_size.
        
        constraint_type_to_idx: Mapping from constraint type strings to indices.
                               Should include 'pad' → 0.
        
        object_name_to_idx: Mapping from object names to category indices.
                           Used to encode the constraint target.
        
        max_constraints_per_image: Maximum number of constraints per image.
                                  Extra constraints are truncated.
        
        device: Target torch device. If None, uses CPU.
    
    Returns:
        Tuple of three tensors:
        - constraint_types: [B, max_constraints] LongTensor of type indices
        - constraint_targets: [B, max_constraints] LongTensor of target indices
        - constraint_values: [B, max_constraints] FloatTensor of values
    
    Example:
        For constraint Constraint(type="count_exact", target="chair", value=3):
        - type tensor gets: constraint_type_to_idx["count_exact"] = 1
        - target tensor gets: object_name_to_idx["chair"] = 42 (example)
        - value tensor gets: 3.0
    """
    batch_size = len(batch_constraints)
    
    # Initialize tensors with zeros (padding)
    constraint_types = torch.zeros(
        batch_size, max_constraints_per_image, dtype=torch.long
    )
    constraint_targets = torch.zeros(
        batch_size, max_constraints_per_image, dtype=torch.long
    )
    constraint_values = torch.zeros(
        batch_size, max_constraints_per_image, dtype=torch.float
    )
    
    # Fill in constraint data
    for i, constraints in enumerate(batch_constraints):
        # Truncate if too many constraints
        constraints = constraints[:max_constraints_per_image]
        
        for j, c in enumerate(constraints):
            # Get type index (default to 0 = pad if unknown)
            type_idx = constraint_type_to_idx.get(c.type, 0)
            
            # Get target object index (default to 0 if unknown)
            target_idx = object_name_to_idx.get(c.target, 0)
            
            # Get numeric value (default to 0.0 if None)
            value = float(c.value) if c.value is not None else 0.0
            
            # Store in tensors
            constraint_types[i, j] = type_idx
            constraint_targets[i, j] = target_idx
            constraint_values[i, j] = value
    
    # Move to device if specified
    if device is not None:
        constraint_types = constraint_types.to(device)
        constraint_targets = constraint_targets.to(device)
        constraint_values = constraint_values.to(device)
    
    return constraint_types, constraint_targets, constraint_values


# =============================================================================
# Utility Functions
# =============================================================================

def get_constraint_type_vocab() -> Dict[str, int]:
    """
    Get the default constraint type vocabulary.
    
    Returns:
        Dictionary mapping constraint type strings to indices.
    """
    return DEFAULT_CONSTRAINT_TYPE_TO_IDX.copy()


def count_constraints_in_batch(batch_constraints: List[List[Constraint]]) -> Dict[str, int]:
    """
    Count constraint types across a batch (for logging/debugging).
    
    Args:
        batch_constraints: List of constraint lists.
    
    Returns:
        Dictionary mapping constraint type → count.
    """
    counts = Counter()
    for constraints in batch_constraints:
        for c in constraints:
            counts[c.type] += 1
    return dict(counts)
