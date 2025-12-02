"""
Scene Program Data Structures
=============================

This module defines the core data structures for representing scene programs
with explicit constraints. A scene program consists of:

1. Objects: Individual entities in the scene (e.g., "chair", "table")
2. Relations: Pairwise relationships between objects (e.g., "left of", "on top of")
3. Constraints: Global logical predicates over the scene (e.g., "exactly 3 chairs")

These structures are used to:
- Parse text prompts into structured representations
- Generate training data with derived constraints
- Convert to tensor format for the diffusion model

Example:
    program = Program(
        objects=[
            SceneObject(name="chair", attributes=["red"]),
            SceneObject(name="chair", attributes=["red"]),
            SceneObject(name="table", attributes=["wooden"]),
        ],
        relations=[
            SceneRelation(subject_idx=0, predicate="left of", object_idx=2),
            SceneRelation(subject_idx=1, predicate="right of", object_idx=2),
        ],
        constraints=[
            Constraint(type="count_exact", target="chair", value=2),
            Constraint(type="exists", target="table", value=None),
        ]
    )
"""

from dataclasses import dataclass, field
from typing import List, Optional, Any, Dict


@dataclass
class SceneObject:
    """
    Represents a single object in the scene.
    
    Attributes:
        name: Category name of the object (e.g., "chair", "person", "car")
              Must match vocabulary in COCO/VG dataset.
        attributes: List of attribute strings (e.g., ["red", "large", "wooden"])
                   Currently for future use; not encoded in base implementation.
        box: Optional bounding box as [x0, y0, x1, y1] in normalized [0,1] coords.
             If None, will be assigned a default/heuristic box during conversion.
    """
    name: str
    attributes: List[str] = field(default_factory=list)
    box: Optional[List[float]] = None  # [x0, y0, x1, y1] normalized to [0, 1]


@dataclass
class SceneRelation:
    """
    Represents a directed relation between two objects.
    
    Attributes:
        subject_idx: Index of the subject object in Program.objects list
        predicate: Relation type string (e.g., "left of", "above", "inside")
                  Must match vocabulary in COCO/VG dataset.
        object_idx: Index of the object in Program.objects list
    
    Note:
        The relation is directed: subject --predicate--> object
        Example: "chair left of table" means chair is to the left of table
    """
    subject_idx: int
    predicate: str
    object_idx: int


@dataclass
class Constraint:
    """
    Represents a global constraint over the scene.
    
    Constraints express logical predicates that standard scene graphs cannot
    capture, such as exact counts, uniqueness, or mutual exclusivity.
    
    Attributes:
        type: The constraint type. Supported types:
            - "count_exact": Exactly N instances of target object
            - "count_min": At least N instances of target object
            - "count_max": At most N instances of target object
            - "exists": Target object must be present (at least 1)
            - "not_exists": Target object must not be present (exactly 0)
            - "unique": Only one object can have the target attribute
            - "mutually_exclusive": If target[0] exists, target[1] cannot (future)
        
        target: What the constraint applies to. Interpretation depends on type:
            - For count/exists: object category name (e.g., "chair")
            - For unique: attribute name (e.g., "red")
            - For mutually_exclusive: could be a tuple of object names
        
        value: The constraint value. Interpretation depends on type:
            - For count_exact/min/max: integer count
            - For exists/not_exists: None (presence is binary)
            - For unique: None
    
    Examples:
        Constraint(type="count_exact", target="chair", value=3)
            → "There must be exactly 3 chairs"
        
        Constraint(type="exists", target="person", value=None)
            → "There must be at least one person"
        
        Constraint(type="unique", target="red", value=None)
            → "Only one object can be red"
    """
    type: str
    target: str  # Object name, attribute, or other identifier
    value: Any = None  # Count, threshold, or None depending on type


@dataclass
class Program:
    """
    A complete scene program with objects, relations, and constraints.
    
    This is the main data structure that represents a parsed scene description.
    It can be:
    - Generated from text prompts via LLM/parser
    - Derived from ground-truth annotations for training
    - Converted to tensor format for the diffusion model
    
    Attributes:
        objects: List of SceneObject instances in the scene
        relations: List of SceneRelation instances connecting objects
        constraints: List of Constraint instances expressing global predicates
    
    Note:
        The order of objects matters - relation indices refer to positions
        in the objects list.
    """
    objects: List[SceneObject] = field(default_factory=list)
    relations: List[SceneRelation] = field(default_factory=list)
    constraints: List[Constraint] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            'objects': [
                {'name': o.name, 'attributes': o.attributes, 'box': o.box}
                for o in self.objects
            ],
            'relations': [
                {'subject_idx': r.subject_idx, 'predicate': r.predicate, 'object_idx': r.object_idx}
                for r in self.relations
            ],
            'constraints': [
                {'type': c.type, 'target': c.target, 'value': c.value}
                for c in self.constraints
            ]
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'Program':
        """Create Program from dictionary."""
        return cls(
            objects=[SceneObject(**o) for o in data.get('objects', [])],
            relations=[SceneRelation(**r) for r in data.get('relations', [])],
            constraints=[Constraint(**c) for c in data.get('constraints', [])]
        )
