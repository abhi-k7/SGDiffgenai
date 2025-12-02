"""
Inference Script: Text → Scene Program → Image
===============================================

This script demonstrates the full text-to-image pipeline:
1. Parse text prompt into a scene program (objects + constraints)
2. Convert program to tensor format
3. Run diffusion sampling with constraint conditioning
4. Decode and save the generated image

Text Parsing:
-------------
Currently uses a simple rule-based parser for demonstration.
In production, you would replace this with an LLM call that:
- Takes the text prompt
- Outputs structured JSON with objects, relations, constraints
- Handles complex linguistic constructs

Usage:
------
    # Basic usage with VG
    python -m project.scripts.sample \\
        --prompt "A man riding a horse" \\
        --checkpoint path/to/checkpoint.ckpt \\
        --config project/configs/config_vg_constraints.yaml \\
        --vocab ./datasets/vg/vocab.json \\
        --output output.png
    
    # With more sampling steps
    python -m project.scripts.sample \\
        --prompt "Two people sitting on a bench" \\
        --checkpoint path/to/checkpoint.ckpt \\
        --config project/configs/config_vg_constraints.yaml \\
        --vocab ./datasets/vg/vocab.json \\
        --ddim_steps 100 \\
        --output people_bench.png

Requirements:
-------------
- Trained constraint-aware SGDiff checkpoint
- Config file matching the checkpoint
- VG vocabulary file (vocab.json from dataset)
"""

import argparse
import os
import sys
import json
from typing import Dict, Tuple, List, Optional

import torch
import numpy as np
from PIL import Image
from omegaconf import OmegaConf

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler

from project.data.scene_program import Program, SceneObject, SceneRelation, Constraint
from project.data.constraint_utils import constraints_to_tensor, get_constraint_type_vocab


# =============================================================================
# Vocabulary Loading
# =============================================================================

def load_vocab_from_file(vocab_path: str) -> Dict:
    """
    Load vocabulary from a JSON file (VG format).
    
    Args:
        vocab_path: Path to vocab.json file
    
    Returns:
        Vocabulary dict with object_name_to_idx, object_idx_to_name,
        pred_name_to_idx, pred_idx_to_name
    """
    with open(vocab_path, 'r') as f:
        vocab = json.load(f)
    
    # Ensure we have all required mappings
    if 'object_idx_to_name' in vocab and 'object_name_to_idx' not in vocab:
        vocab['object_name_to_idx'] = {name: i for i, name in enumerate(vocab['object_idx_to_name'])}
    if 'pred_idx_to_name' in vocab and 'pred_name_to_idx' not in vocab:
        vocab['pred_name_to_idx'] = {name: i for i, name in enumerate(vocab['pred_idx_to_name'])}
    
    # Create reverse mappings if needed
    if 'object_name_to_idx' in vocab and 'object_idx_to_name' not in vocab:
        vocab['object_idx_to_name'] = {i: name for name, i in vocab['object_name_to_idx'].items()}
    if 'pred_name_to_idx' in vocab and 'pred_idx_to_name' not in vocab:
        vocab['pred_idx_to_name'] = {i: name for name, i in vocab['pred_name_to_idx'].items()}
    
    return vocab


# Fallback demo vocabulary (subset of common VG objects)
DEMO_VG_OBJECTS = [
    '__image__', 'person', 'man', 'woman', 'boy', 'girl', 'child',
    'tree', 'building', 'sky', 'grass', 'ground', 'water', 'road', 'street',
    'car', 'bus', 'truck', 'train', 'plane', 'boat', 'bike', 'motorcycle',
    'dog', 'cat', 'horse', 'bird', 'elephant', 'cow', 'sheep',
    'table', 'chair', 'bench', 'bed', 'couch', 'desk',
    'window', 'door', 'wall', 'floor', 'ceiling', 'roof',
    'shirt', 'pants', 'hat', 'glasses', 'shoe', 'bag',
    'food', 'plate', 'cup', 'bottle', 'bowl',
    'phone', 'laptop', 'tv', 'clock', 'lamp', 'sign',
    'flower', 'plant', 'rock', 'mountain', 'cloud', 'sun',
    'hand', 'head', 'face', 'hair', 'leg', 'arm'
]

DEMO_VG_PREDICATES = [
    '__in_image__', 'on', 'has', 'wearing', 'of', 'in', 'near', 'with',
    'above', 'below', 'behind', 'in front of', 'under', 'on top of',
    'next to', 'beside', 'holding', 'riding', 'sitting on', 'standing on',
    'walking on', 'looking at', 'watching', 'eating', 'playing',
    'left of', 'right of', 'inside', 'outside', 'between',
    'attached to', 'part of', 'belonging to', 'made of', 'covered by',
    'hanging from', 'lying on', 'parked on', 'along', 'across',
    'against', 'over', 'around', 'at', 'from', 'to'
]


def get_demo_vocab() -> Dict:
    """
    Get a demo vocabulary for VG (fallback if no vocab file provided).
    
    In production, always load from the actual vocab.json file.
    """
    object_name_to_idx = {name: i for i, name in enumerate(DEMO_VG_OBJECTS)}
    object_idx_to_name = {i: name for i, name in enumerate(DEMO_VG_OBJECTS)}
    pred_name_to_idx = {name: i for i, name in enumerate(DEMO_VG_PREDICATES)}
    pred_idx_to_name = {i: name for i, name in enumerate(DEMO_VG_PREDICATES)}
    
    return {
        'object_name_to_idx': object_name_to_idx,
        'object_idx_to_name': object_idx_to_name,
        'pred_name_to_idx': pred_name_to_idx,
        'pred_idx_to_name': pred_idx_to_name,
    }


# =============================================================================
# Text to Program Parser
# =============================================================================

def parse_text_to_program(prompt: str, vocab: Dict) -> Program:
    """
    Parse a text prompt into a structured Program.
    
    This is a SIMPLE RULE-BASED PARSER for demonstration.
    
    In production, replace this with an LLM call:
    1. Send prompt to LLM with few-shot examples
    2. LLM returns JSON with objects, relations, constraints
    3. Parse JSON into Program dataclass
    
    Current capabilities:
    - Detects numbers followed by object names ("3 chairs")
    - Detects standalone object names ("a table")
    - Creates count_exact constraints for detected objects
    
    Args:
        prompt: Natural language text prompt
        vocab: Vocabulary dict with object_name_to_idx
    
    Returns:
        Program with objects and constraints
    
    Example:
        "Three red chairs and a wooden table"
        → Program(
            objects=[chair, chair, chair, table],
            constraints=[count_exact(chair, 3), count_exact(table, 1)]
          )
    """
    # Get known object names from vocabulary
    known_objects = set(vocab.get('object_name_to_idx', {}).keys())
    known_objects.discard('__image__')  # Remove special token
    known_objects.discard('NONE')
    
    # Normalize prompt
    prompt_lower = prompt.lower()
    words = prompt_lower.replace(',', ' ').replace('.', ' ').split()
    
    # Number words to digits
    number_words = {
        'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
        'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
        'a': 1, 'an': 1, 'the': 1
    }
    
    # Track detected objects and their counts
    object_counts = {}
    
    i = 0
    while i < len(words):
        word = words[i]
        
        # Check for number (digit or word)
        count = None
        if word.isdigit():
            count = int(word)
        elif word in number_words:
            count = number_words[word]
        
        if count is not None and i + 1 < len(words):
            # Look for object name after number
            # Try single word first
            next_word = words[i + 1].rstrip('s')  # Remove plural
            
            if next_word in known_objects:
                object_counts[next_word] = object_counts.get(next_word, 0) + count
                i += 2
                continue
            
            # Try two-word object names (e.g., "dining table")
            if i + 2 < len(words):
                two_word = f"{words[i + 1]} {words[i + 2]}".rstrip('s')
                if two_word in known_objects:
                    object_counts[two_word] = object_counts.get(two_word, 0) + count
                    i += 3
                    continue
        
        # Check for standalone object name (without number)
        word_singular = word.rstrip('s')
        if word_singular in known_objects:
            # Only add if not already counted with a number
            if word_singular not in object_counts:
                object_counts[word_singular] = 1
        
        # Try two-word object names
        if i + 1 < len(words):
            two_word = f"{word} {words[i + 1]}".rstrip('s')
            if two_word in known_objects and two_word not in object_counts:
                object_counts[two_word] = 1
                i += 1
        
        i += 1
    
    # Build Program from detected objects
    objects = []
    constraints = []
    
    for obj_name, count in object_counts.items():
        # Add object instances
        for _ in range(count):
            objects.append(SceneObject(name=obj_name))
        
        # Add count constraint
        constraints.append(Constraint(
            type="count_exact",
            target=obj_name,
            value=count
        ))
    
    # Default: if nothing detected, add a generic scene
    if not objects:
        print(f"[Parser] Warning: No objects detected in '{prompt}', using default")
        objects = [SceneObject(name="person")]
        constraints = [Constraint(type="count_exact", target="person", value=1)]
    
    program = Program(objects=objects, constraints=constraints)
    
    # Log what was parsed
    print(f"[Parser] Parsed '{prompt}':")
    print(f"  Objects: {[o.name for o in objects]}")
    print(f"  Constraints: {[(c.type, c.target, c.value) for c in constraints]}")
    
    return program


# =============================================================================
# Program to Tensors
# =============================================================================

def program_to_tensors(
    program: Program,
    vocab: Dict,
    device: torch.device,
    max_constraints: int = 10
) -> Tuple[torch.Tensor, ...]:
    """
    Convert a Program to tensor format for the model.
    
    Creates:
    - Object tensor (category IDs)
    - Box tensor (heuristic grid layout)
    - Triple tensor (only __in_image__ edges)
    - Index tensors (obj_to_img, triple_to_img)
    - Constraint tensors
    
    Args:
        program: Program with objects and constraints
        vocab: Vocabulary dict
        device: Target torch device
        max_constraints: Maximum constraints (must match model config)
    
    Returns:
        Tuple of tensors ready for the model
    """
    object_name_to_idx = vocab.get('object_name_to_idx', {})
    pred_name_to_idx = vocab.get('pred_name_to_idx', {})
    
    # =========================================================================
    # Build object tensor
    # =========================================================================
    objs = []
    for obj in program.objects:
        obj_idx = object_name_to_idx.get(obj.name, 0)
        objs.append(obj_idx)
    
    # Add __image__ node (required by SGDiff)
    image_idx = object_name_to_idx.get('__image__', 0)
    objs.append(image_idx)
    
    # =========================================================================
    # Build box tensor (heuristic grid layout)
    # =========================================================================
    # Arrange objects in a grid pattern
    n_objects = len(program.objects)
    boxes = []
    
    if n_objects > 0:
        # Calculate grid dimensions
        cols = int(np.ceil(np.sqrt(n_objects)))
        rows = int(np.ceil(n_objects / cols))
        
        for i in range(n_objects):
            row = i // cols
            col = i % cols
            
            # Add some padding and randomness
            pad = 0.05
            cell_w = (1.0 - 2 * pad) / cols
            cell_h = (1.0 - 2 * pad) / rows
            
            x0 = pad + col * cell_w + 0.1 * cell_w
            y0 = pad + row * cell_h + 0.1 * cell_h
            x1 = pad + (col + 1) * cell_w - 0.1 * cell_w
            y1 = pad + (row + 1) * cell_h - 0.1 * cell_h
            
            boxes.append([x0, y0, x1, y1])
    
    # Add __image__ node box (full image)
    boxes.append([0.0, 0.0, 1.0, 1.0])
    
    # =========================================================================
    # Build triple tensor
    # =========================================================================
    # For simplicity, only add __in_image__ edges
    # (connecting each object to the image node)
    in_image_pred = pred_name_to_idx.get('__in_image__', 0)
    image_node_idx = len(objs) - 1
    
    triples = []
    for i in range(len(objs) - 1):  # All objects except __image__
        triples.append([i, in_image_pred, image_node_idx])
    
    # Handle empty case
    if not triples:
        triples = [[0, in_image_pred, 0]]  # Dummy triple
    
    # =========================================================================
    # Convert to tensors
    # =========================================================================
    objs_tensor = torch.LongTensor(objs).to(device)
    boxes_tensor = torch.FloatTensor(boxes).to(device)
    triples_tensor = torch.LongTensor(triples).to(device)
    
    # Index tensors (single image, so all zeros)
    obj_to_img = torch.zeros(len(objs), dtype=torch.long, device=device)
    triple_to_img = torch.zeros(len(triples), dtype=torch.long, device=device)
    
    # =========================================================================
    # Convert constraints to tensors
    # =========================================================================
    constraint_type_to_idx = get_constraint_type_vocab()
    
    c_types, c_targets, c_values = constraints_to_tensor(
        batch_constraints=[program.constraints],
        constraint_type_to_idx=constraint_type_to_idx,
        object_name_to_idx=object_name_to_idx,
        max_constraints_per_image=max_constraints,
        device=device
    )
    
    return (
        objs_tensor,      # [O]
        boxes_tensor,     # [O, 4]
        triples_tensor,   # [T, 3]
        obj_to_img,       # [O]
        triple_to_img,    # [T]
        c_types,          # [1, max_constraints]
        c_targets,        # [1, max_constraints]
        c_values,         # [1, max_constraints]
    )


# =============================================================================
# Main Sampling Function
# =============================================================================

def main():
    """Main sampling function."""
    parser = argparse.ArgumentParser(description="Text to Image with Constraints")
    
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Text prompt describing the scene"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained checkpoint"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to config file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output.png",
        help="Output image path"
    )
    parser.add_argument(
        "--ddim_steps",
        type=int,
        default=50,
        help="Number of DDIM sampling steps"
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Unconditional guidance scale (1.0 = no guidance)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--vocab",
        type=str,
        default=None,
        help="Path to vocab.json file (VG format). If not provided, uses demo vocab."
    )
    
    args = parser.parse_args()
    
    # Set seed if provided
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
    
    # =========================================================================
    # Load config and model
    # =========================================================================
    print(f"\n[Sample] Loading config from: {args.config}")
    config = OmegaConf.load(args.config)
    
    print(f"[Sample] Instantiating model...")
    model = instantiate_from_config(config.model)
    
    print(f"[Sample] Loading checkpoint from: {args.checkpoint}")
    sd = torch.load(args.checkpoint, map_location="cpu")
    if "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=False)
    
    # Move to GPU and set to eval mode
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    print(f"[Sample] Model loaded on {device}")
    
    # =========================================================================
    # Get vocabulary
    # =========================================================================
    # Load from file if provided, otherwise use demo vocab
    if args.vocab and os.path.exists(args.vocab):
        print(f"[Sample] Loading vocabulary from: {args.vocab}")
        vocab = load_vocab_from_file(args.vocab)
    else:
        print(f"[Sample] Using demo vocabulary (for full vocab, provide --vocab path)")
        vocab = get_demo_vocab()
    print(f"[Sample] Vocabulary: {len(vocab['object_name_to_idx'])} objects, {len(vocab['pred_name_to_idx'])} predicates")
    
    # =========================================================================
    # Parse text to program
    # =========================================================================
    print(f"\n[Sample] Prompt: '{args.prompt}'")
    program = parse_text_to_program(args.prompt, vocab)
    
    # =========================================================================
    # Convert program to tensors
    # =========================================================================
    print(f"\n[Sample] Converting program to tensors...")
    (objs, boxes, triples, obj_to_img, triple_to_img,
     c_types, c_targets, c_values) = program_to_tensors(program, vocab, device)
    
    # Create dummy image tensor (needed for batch format)
    # The actual image values don't matter for conditioning
    dummy_img = torch.zeros(1, 3, 256, 256, device=device)
    
    # Build full input tuple
    graph_with_constraints = (
        dummy_img,
        objs,
        boxes,
        triples,
        obj_to_img,
        triple_to_img,
        c_types,
        c_targets,
        c_values
    )
    
    # =========================================================================
    # Get conditioning
    # =========================================================================
    print(f"[Sample] Computing conditioning...")
    with torch.no_grad():
        c = model.get_learned_conditioning(graph_with_constraints)
    
    # =========================================================================
    # Run DDIM sampling
    # =========================================================================
    print(f"\n[Sample] Running DDIM sampling with {args.ddim_steps} steps...")
    sampler = DDIMSampler(model)
    
    # Latent shape: [batch, channels, height, width]
    # For 256x256 images with f8 downsampling: 256/8 = 32
    shape = [4, 32, 32]
    
    with torch.no_grad():
        samples, _ = sampler.sample(
            S=args.ddim_steps,
            conditioning=c,
            batch_size=1,
            shape=shape,
            verbose=True,
            unconditional_guidance_scale=args.scale,
        )
        
        # Decode latents to image
        print(f"[Sample] Decoding latents...")
        x_samples = model.decode_first_stage(samples)
        
        # Normalize to [0, 1]
        x_samples = torch.clamp((x_samples + 1.0) / 2.0, min=0.0, max=1.0)
    
    # =========================================================================
    # Save output
    # =========================================================================
    # Convert to numpy and save
    img = x_samples[0].cpu().permute(1, 2, 0).numpy()
    img = (img * 255).astype(np.uint8)
    
    # Create output directory if needed
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    Image.fromarray(img).save(args.output)
    print(f"\n[Sample] Saved image to: {args.output}")
    
    # Log summary
    print(f"\n[Sample] Summary:")
    print(f"  Prompt: {args.prompt}")
    print(f"  Objects: {[o.name for o in program.objects]}")
    print(f"  Constraints: {[(c.type, c.target, c.value) for c in program.constraints]}")
    print(f"  Output: {args.output}")


if __name__ == "__main__":
    main()
