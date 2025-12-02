"""
PyTorch Lightning DataModule for Constraint-Aware Training
==========================================================

This module provides a DataModule that:
1. Instantiates COCOWithConstraints datasets for train/val/test
2. Creates DataLoaders with the constraint-aware collate function
3. Handles all the plumbing for PyTorch Lightning training

The collate function is crucial - it's where constraints are derived
from ground-truth annotations and converted to tensors.

Usage:
    data_module = ConstraintDataModuleFromConfig(
        batch_size=8,
        num_workers=4,
        train={'target': 'project.data.coco_with_constraints.COCOWithConstraints', ...},
        validation={'target': 'project.data.coco_with_constraints.COCOWithConstraints', ...},
    )
    data_module.setup()
    train_loader = data_module.train_dataloader()
"""

import torch
from torch.utils.data import DataLoader
from functools import partial
from typing import Dict, Optional
import pytorch_lightning as pl

from ldm.util import instantiate_from_config
from .vg_with_constraints import vg_with_constraints_collate_fn
from .coco_with_constraints import coco_with_constraints_collate_fn


class ConstraintDataModuleFromConfig(pl.LightningDataModule):
    """
    DataModule for constraint-augmented datasets (VG or COCO).
    
    This is designed to work with the SGDiff training infrastructure.
    It follows the same pattern as the original DataModuleFromConfig
    but adds constraint handling.
    
    Automatically detects whether VG or COCO dataset is being used
    and selects the appropriate collate function.
    
    Args:
        batch_size: Number of images per batch
        train: Config dict for training dataset (with 'target' and 'params')
        validation: Config dict for validation dataset
        test: Config dict for test dataset (optional)
        num_workers: Number of DataLoader workers
        wrap: Whether to wrap dataset (unused, for compatibility)
    """
    
    def __init__(
        self,
        batch_size: int,
        train: Optional[Dict] = None,
        validation: Optional[Dict] = None,
        test: Optional[Dict] = None,
        num_workers: int = 4,
        wrap: bool = False,
    ):
        super().__init__()
        
        # Store configuration
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.wrap = wrap  # Kept for compatibility, not used
        
        # Store dataset configs
        # These will be instantiated in setup()
        self.dataset_configs = {
            'train': train,
            'validation': validation,
            'test': test,
        }
        
        # Will hold instantiated datasets
        self.datasets = {}
    
    def prepare_data(self):
        """
        Called only on rank 0 for distributed training.
        Use for downloading data, etc.
        
        We don't need to do anything here since COCO data
        should already be downloaded.
        """
        pass
    
    def setup(self, stage: Optional[str] = None):
        """
        Instantiate datasets.
        
        Called on every GPU in distributed training.
        
        Args:
            stage: 'fit', 'validate', 'test', or None (all)
        """
        for split, config in self.dataset_configs.items():
            if config is not None:
                print(f"[DataModule] Setting up {split} dataset...")
                self.datasets[split] = instantiate_from_config(config)
                print(f"[DataModule] {split}: {len(self.datasets[split])} samples")
    
    def _get_collate_fn(self, split: str = 'train'):
        """
        Get the collate function for a specific split.
        
        The collate function needs access to the dataset's vocabulary
        and constraint settings, so we create it dynamically.
        
        Automatically selects VG or COCO collate function based on
        the dataset class name.
        
        Args:
            split: 'train', 'validation', or 'test'
        
        Returns:
            Collate function configured for this dataset
        """
        dataset = self.datasets.get(split)
        if dataset is None:
            return None
        
        # Detect dataset type and select appropriate collate function
        dataset_class_name = dataset.__class__.__name__
        if 'VG' in dataset_class_name:
            collate_fn = vg_with_constraints_collate_fn
        else:
            collate_fn = coco_with_constraints_collate_fn
        
        # Create a partial function with the dataset's vocab and settings
        return partial(
            collate_fn,
            vocab=dataset.vocab,
            constraint_type_to_idx=dataset.constraint_type_to_idx,
            max_constraints_per_image=dataset.max_constraints_per_image
        )
    
    def train_dataloader(self) -> DataLoader:
        """
        Create training DataLoader.
        
        Returns:
            DataLoader for training with:
            - Shuffling enabled
            - Custom collate function for constraints
            - Pin memory for faster GPU transfer
            - Drop last incomplete batch
        """
        return DataLoader(
            self.datasets['train'],
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=self._get_collate_fn('train'),
            pin_memory=True,
            drop_last=True  # Avoid issues with variable batch sizes
        )
    
    def val_dataloader(self) -> DataLoader:
        """
        Create validation DataLoader.
        
        Returns:
            DataLoader for validation with:
            - No shuffling
            - Custom collate function for constraints
        """
        return DataLoader(
            self.datasets['validation'],
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self._get_collate_fn('validation'),
            pin_memory=True
        )
    
    def test_dataloader(self) -> Optional[DataLoader]:
        """
        Create test DataLoader if test dataset exists.
        
        Returns:
            DataLoader for testing, or None if no test dataset
        """
        if 'test' not in self.datasets:
            return None
        
        return DataLoader(
            self.datasets['test'],
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self._get_collate_fn('test'),
            pin_memory=True
        )
