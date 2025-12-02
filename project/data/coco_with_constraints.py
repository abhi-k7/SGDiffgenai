"""
COCO Dataset with Derived Constraints
=====================================

This module extends the standard COCO dataset loader to include
derived constraints for training the constraint-aware diffusion model.

The key insight is that during training, we don't have text prompts
with explicit constraints. Instead, we derive "ground truth" constraints
from the actual object annotations. For example:
- Image has 3 chairs → Constraint(type="count_exact", target="chair", value=3)

This creates aligned (image, graph, constraints) triplets for training.

The collate function handles:
1. Standard SGDiff batch collation (images, objects, boxes, triples, indices)
2. Constraint derivation from the ground-truth object annotations
3. Constraint tensorization for the ConstraintEncoder
"""

import torch
from torch.utils.data import Dataset
from typing import Dict, Tuple, List, Any

# Import the base COCO dataset from SGDiff
from ldm.data.coco import CocoDatabase

# Import our constraint utilities
from .constraint_utils import (
    derive_constraints_from_graph,
    constraints_to_tensor,
    get_constraint_type_vocab
)


class COCOWithConstraints(CocoDatabase):
    """
    COCO dataset that includes derived constraints for each image.
    
    Extends the standard CocoDatabase to:
    1. Store constraint-related vocabulary
    2. Provide constraint type mapping for the encoder
    
    The actual constraint derivation happens in the collate function
    (after batching) since constraints are derived from the full
    object list per image.
    
    Args:
        All arguments from CocoDatabase, plus:
        max_constraints_per_image: Maximum constraints to keep per image.
                                  Defaults to 10.
    
    Usage:
        dataset = COCOWithConstraints(
            image_dir="./datasets/coco/images/train2017",
            instances_json="./datasets/coco/annotations/instances_train2017.json",
            stuff_json="./datasets/coco/annotations/stuff_train2017.json",
            stuff_only=True,
            image_size=256,
            max_constraints_per_image=10
        )
    """
    
    def __init__(
        self,
        image_dir: str,
        instances_json: str,
        stuff_json: str = None,
        stuff_only: bool = True,
        image_size: int = 256,
        max_constraints_per_image: int = 10,
        **kwargs
    ):
        # Initialize base COCO dataset
        # This sets up self.vocab with object_name_to_idx, pred_name_to_idx, etc.
        super().__init__(
            image_dir=image_dir,
            instances_json=instances_json,
            stuff_json=stuff_json,
            stuff_only=stuff_only,
            image_size=image_size,
            **kwargs
        )
        
        # Store constraint-specific settings
        self.max_constraints_per_image = max_constraints_per_image
        
        # Define constraint type vocabulary
        # This maps constraint type strings to integer indices
        self.constraint_type_to_idx = get_constraint_type_vocab()
        self.num_constraint_types = len(self.constraint_type_to_idx)
        
        # Log dataset info
        print(f"[COCOWithConstraints] Initialized with {len(self)} images")
        print(f"[COCOWithConstraints] Object vocab size: {len(self.vocab['object_name_to_idx'])}")
        print(f"[COCOWithConstraints] Predicate vocab size: {len(self.vocab['pred_name_to_idx'])}")
        print(f"[COCOWithConstraints] Max constraints per image: {max_constraints_per_image}")


def coco_with_constraints_collate_fn(
    batch: List[Tuple],
    vocab: Dict,
    constraint_type_to_idx: Dict[str, int],
    max_constraints_per_image: int = 10
) -> Tuple[torch.Tensor, ...]:
    """
    Collate function for COCOWithConstraints dataset.
    
    This function:
    1. Collates the standard SGDiff batch (images, objects, boxes, triples)
    2. Derives constraints from the ground-truth object annotations
    3. Converts constraints to tensor format
    
    Args:
        batch: List of (image, objs, boxes, triples) tuples from __getitem__
        vocab: Dataset vocabulary with object_name_to_idx, object_idx_to_name
        constraint_type_to_idx: Mapping from constraint types to indices
        max_constraints_per_image: Maximum constraints per image
    
    Returns:
        Tuple of 9 tensors:
        - all_imgs: [B, 3, H, W] batch of images
        - all_objs: [total_O] concatenated object category IDs
        - all_boxes: [total_O, 4] concatenated bounding boxes
        - all_triples: [total_T, 3] concatenated relation triples
        - all_obj_to_img: [total_O] maps each object to image index
        - all_triple_to_img: [total_T] maps each triple to image index
        - constraint_types: [B, max_constraints] constraint type indices
        - constraint_targets: [B, max_constraints] target object indices
        - constraint_values: [B, max_constraints] constraint values
    """
    # =========================================================================
    # Step 1: Standard SGDiff collation
    # =========================================================================
    # This is essentially the same as coco_collate_fn from ldm/data/coco.py
    
    all_imgs = []
    all_objs = []
    all_boxes = []
    all_triples = []
    all_obj_to_img = []
    all_triple_to_img = []
    
    # Track offset for object indices across images
    # (triples reference objects by index, so we need to adjust)
    obj_offset = 0
    
    for i, (img, objs, boxes, triples) in enumerate(batch):
        # Add image (with batch dimension)
        all_imgs.append(img[None])
        
        # Skip empty samples
        if objs.dim() == 0 or triples.dim() == 0:
            continue
        
        # Get counts
        O = objs.size(0)  # Number of objects in this image
        T = triples.size(0)  # Number of triples in this image
        
        # Add objects and boxes
        all_objs.append(objs)
        all_boxes.append(boxes)
        
        # Adjust triple indices by offset and add
        triples = triples.clone()
        triples[:, 0] += obj_offset  # Subject index
        triples[:, 2] += obj_offset  # Object index
        all_triples.append(triples)
        
        # Create mapping tensors
        all_obj_to_img.append(torch.LongTensor(O).fill_(i))
        all_triple_to_img.append(torch.LongTensor(T).fill_(i))
        
        # Update offset for next image
        obj_offset += O
    
    # Concatenate all tensors
    all_imgs = torch.cat(all_imgs)
    all_objs = torch.cat(all_objs)
    all_boxes = torch.cat(all_boxes)
    all_triples = torch.cat(all_triples)
    all_obj_to_img = torch.cat(all_obj_to_img)
    all_triple_to_img = torch.cat(all_triple_to_img)
    
    batch_size = all_imgs.shape[0]
    
    # =========================================================================
    # Step 2: Derive constraints from ground-truth graph
    # =========================================================================
    # For each image, count objects and create count_exact constraints
    
    batch_constraints = derive_constraints_from_graph(
        objs=all_objs,
        obj_to_img=all_obj_to_img,
        vocab=vocab,
        batch_size=batch_size
    )
    
    # =========================================================================
    # Step 3: Convert constraints to tensors
    # =========================================================================
    
    constraint_types, constraint_targets, constraint_values = constraints_to_tensor(
        batch_constraints=batch_constraints,
        constraint_type_to_idx=constraint_type_to_idx,
        object_name_to_idx=vocab.get('object_name_to_idx', {}),
        max_constraints_per_image=max_constraints_per_image
    )
    
    # =========================================================================
    # Return extended batch tuple
    # =========================================================================
    # The first 6 elements match standard SGDiff format
    # The last 3 elements are the constraint tensors
    
    return (
        all_imgs,           # [B, 3, H, W]
        all_objs,           # [total_O]
        all_boxes,          # [total_O, 4]
        all_triples,        # [total_T, 3]
        all_obj_to_img,     # [total_O]
        all_triple_to_img,  # [total_T]
        constraint_types,   # [B, max_constraints]
        constraint_targets, # [B, max_constraints]
        constraint_values,  # [B, max_constraints]
    )
