#!/usr/bin/env python3
"""
LIDC-IDRI 3D Preprocessing Script
Parse DICOM files and automatically generate lung masks for 3D analysis
"""

import os
import numpy as np
import nibabel as nib
import tqdm
from pathlib import Path
import logging
import json
from monai.data import partition_dataset

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

try:
    import pylidc as pl
    from skimage.morphology import binary_closing, ball
except ImportError as e:
    logger.error(f"Missing required packages: {e}")
    logger.info("Please install: pip install pylidc scikit-image nibabel numpy")
    exit(1)


def create_output_directories(base_dir=None):
    """Create output directories for images and labels"""
    if base_dir is None:
        # Use relative path from script location - output to data/lung3d
        script_dir = Path(
            __file__
        ).parent.parent.parent.parent  # Go up one more level to Zig-RiR root
        base_dir = script_dir / "data" / "lung3d"

    # Ensure base_dir is a Path object
    if isinstance(base_dir, str):
        base_dir = Path(base_dir)
    images_dir = Path(base_dir) / "imagesTr"
    labels_dir = Path(base_dir) / "labelsTr"

    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Created output directories:")
    logger.info(f"  Images: {images_dir}")
    logger.info(f"  Labels: {labels_dir}")

    return images_dir, labels_dir


def create_dataset_json(output_dir, train_files, val_files):
    """Create dataset.json with relative paths"""
    dataset_json = {
        "name": "LungLIDC",
        "tensorImageSize": "3D",
        "modality": {"0": "CT"},
        "labels": {"0": "background", "1": "lung"},
        "numTraining": len(train_files),
        "numTest": 0,
        "training": train_files,
        "test": [],
        "validation": val_files,
    }

    json_path = output_dir / "dataset.json"
    with open(json_path, "w") as f:
        json.dump(dataset_json, f, indent=2)

    logger.info(f"Dataset.json saved to: {json_path}")
    return json_path


def process_scan(scan, images_dir, labels_dir):
    """Process a single scan and save volume + lung mask"""
    try:
        # Get the volume data (Z, Y, X) in HU units
        vol = scan.to_volume(verbose=False)

        # Create basic lung mask: tissue with HU < -400 (air/lung)
        mask = vol < -400

        # Apply morphological closing to fill gaps in lung tissue
        mask = binary_closing(mask, ball(2))

        # Resample to uniform 1.0mm spacing using scipy
        from scipy.ndimage import zoom

        current_spacing = np.array(scan.spacings)
        target_spacing = np.array([1.0, 1.0, 1.0])
        zoom_factors = current_spacing / target_spacing

        vol_resampled = zoom(vol, zoom_factors, order=1)
        mask_resampled = zoom(mask, zoom_factors, order=0)  # Nearest neighbor for mask

        # Create proper affine matrix from DICOM information
        # Build affine matrix from spacing and origin
        affine = np.eye(4)
        affine[0, 0] = target_spacing[0]  # x spacing
        affine[1, 1] = target_spacing[1]  # y spacing
        affine[2, 2] = target_spacing[2]  # z spacing

        # Note: For complete origin/direction info, we'd need to access DICOM headers
        # This is a simplified version - pylidc may not provide full orientation info
        # The scan.origin might be available depending on pylidc version
        try:
            if hasattr(scan, "origin") and scan.origin is not None:
                affine[:3, 3] = scan.origin
        except:
            pass  # Use default origin [0, 0, 0] if not available

        # Save resampled volume as NIfTI (float32 for HU values)
        vol_nii = nib.Nifti1Image(vol_resampled.astype(np.float32), affine)
        vol_path = images_dir / f"lidc_{scan.id:04d}.nii.gz"
        nib.save(vol_nii, vol_path)

        # Save lung mask as NIfTI (uint8 for mask)
        mask_nii = nib.Nifti1Image(mask_resampled.astype(np.uint8), affine)
        mask_path = labels_dir / f"lidc_{scan.id:04d}_lungmask.nii.gz"
        nib.save(mask_nii, mask_path)

        logger.info(f"Processed scan {scan.id}: {vol_path.name} + {mask_path.name}")
        logger.info(f"  Original shape: {vol.shape}, spacing: {scan.spacings}")
        logger.info(
            f"  Resampled shape: {vol_resampled.shape}, spacing: [1.0, 1.0, 1.0]"
        )

        return True

    except Exception as e:
        logger.error(f"Failed to process scan {scan.id}: {e}")
        return False


def main():
    """Main processing function"""
    logger.info("Starting LIDC-IDRI 3D preprocessing...")

    # Configure pylidc to use our local LIDC-IDRI data
    import pylidc as pl
    import os

    # Use relative path from script location
    script_dir = Path(
        __file__
    ).parent.parent.parent.parent  # Go up one more level to Zig-RiR root
    lidc_data_path = script_dir / "training" / "LIDC-IDRI"
    output_base_path = script_dir / "data" / "lung3d"

    # Set the environment variable for pylidc
    os.environ["PYLIDC_LIDC_IDRI_PATH"] = str(lidc_data_path)

    print(f"Setting PYLIDC_LIDC_IDRI_PATH to: {lidc_data_path}")
    print(f"Path exists: {lidc_data_path.exists()}")

    # Skip creating config file - rely only on environment variable
    logger.info(f"Set PYLIDC_LIDC_IDRI_PATH to: {str(lidc_data_path)}")

    # Force pylidc to reload configuration
    import importlib

    importlib.reload(pl)

    # Test configuration
    try:
        test_scan = pl.query(pl.Scan).first()
        test_path = test_scan.get_path_to_dicom_files()
        logger.info(f"pylidc configuration successful, using path: {test_path}")
    except Exception as e:
        logger.error(f"Failed to configure pylidc: {e}")
        logger.info("Please ensure LIDC-IDRI DICOM data is properly configured")
        logger.info(
            "Make sure the environment variable PYLIDC_LIDC_IDRI_PATH is set correctly"
        )
        return

    # Create output directories
    images_dir, labels_dir = create_output_directories()

    try:
        # Query all scans from pylidc
        scans = pl.query(pl.Scan)
        total_scans = scans.count()

        logger.info(f"Found {total_scans} scans in LIDC-IDRI dataset")

        # Process each scan with progress bar and collect file info
        successful = 0
        failed = 0
        processed_files = []

        for scan in tqdm.tqdm(scans, desc="Processing scans", total=total_scans):
            if process_scan(scan, images_dir, labels_dir):
                # Collect file information for dataset.json
                vol_path = images_dir / f"lidc_{scan.id:04d}.nii.gz"
                mask_path = labels_dir / f"lidc_{scan.id:04d}_lungmask.nii.gz"
                processed_files.append(
                    {
                        "image": str(vol_path),
                        "label": str(mask_path),
                        "scan_id": scan.id,
                    }
                )
                successful += 1
            else:
                failed += 1

        logger.info(f"Processing complete!")
        logger.info(f"  Successful: {successful}")
        logger.info(f"  Failed: {failed}")
        logger.info(f"  Total: {total_scans}")

        # Create dataset.json with train/val split (80/20)
        if processed_files:
            logger.info("Creating dataset.json with 80/20 train/val split...")

            # Create data pairs for partitioning
            data_pairs = []
            for file_info in processed_files:
                data_pairs.append(
                    {"image": file_info["image"], "label": file_info["label"]}
                )

            # Partition dataset (80% train, 20% validation)
            train_pairs, val_pairs = partition_dataset(
                data_pairs, ratios=[0.8, 0.2], shuffle=True, seed=42
            )

            # Convert to relative paths for dataset.json
            train_files = []
            val_files = []

            for pair in train_pairs:
                img_rel = "./imagesTr/" + Path(pair["image"]).name
                lbl_rel = "./labelsTr/" + Path(pair["label"]).name
                train_files.append({"image": img_rel, "label": lbl_rel})

            for pair in val_pairs:
                img_rel = "./imagesTr/" + Path(pair["image"]).name
                lbl_rel = "./labelsTr/" + Path(pair["label"]).name
                val_files.append({"image": img_rel, "label": lbl_rel})

            # Create dataset.json
            create_dataset_json(output_base_path, train_files, val_files)

            logger.info(f"Dataset split:")
            logger.info(f"  Training samples: {len(train_files)}")
            logger.info(f"  Validation samples: {len(val_files)}")

        # List final outputs
        logger.info(f"\nOutput files:")
        logger.info(f"  Images: {len(list(images_dir.glob('*.nii.gz')))} files")
        logger.info(
            f"  Labels: {len(list(labels_dir.glob('*_lungmask.nii.gz')))} files"
        )

    except Exception as e:
        logger.error(f"Critical error during processing: {e}")
        raise


if __name__ == "__main__":
    main()
