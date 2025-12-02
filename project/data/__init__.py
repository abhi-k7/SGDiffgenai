"""
Data module for constraint-aware SGDiff.

Contains:
- scene_program.py: Data structures for scene programs (Program, Constraint, etc.)
- constraint_utils.py: Utilities to derive constraints from ground-truth graphs
- vg_with_constraints.py: Visual Genome dataset wrapper that adds derived constraints
- coco_with_constraints.py: COCO dataset wrapper that adds derived constraints (alternative)
- datamodule.py: PyTorch Lightning DataModule for training
"""

from .scene_program import Program, SceneObject, SceneRelation, Constraint
from .constraint_utils import derive_constraints_from_graph, constraints_to_tensor
from .vg_with_constraints import VGWithConstraints, VGTrainWithConstraints, VGValidationWithConstraints
from .coco_with_constraints import COCOWithConstraints
from .datamodule import ConstraintDataModuleFromConfig
