"""
Models module for constraint-aware SGDiff.

Contains:
- constraint_encoder.py: Neural network that encodes constraints into tokens
- constraint_aware_cgip.py: Wrapper combining CGIP (graph encoder) + ConstraintEncoder
"""

from .constraint_encoder import ConstraintEncoder
from .constraint_aware_cgip import ConstraintAwareCGIP
