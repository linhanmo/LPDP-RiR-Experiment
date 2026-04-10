#!/usr/bin/env python3
"""
LIDC-IDRI to nnUNet-3D Format Converter with Advanced Preprocessing
Convert preprocessed LIDC-IDRI .nii.gz files to nnUNet-3D format with:
- Foreground detection and cropping based on lung masks
- Data type conversion (float64 -> uint16/int16)
- Attribute extraction and saving to .pkl files
- Global foreground distribution statistics
- Memory-optimized processing for large datasets
"""

import os
import json
import pickle
import gc
import nibabel as nib
import numpy as np
from pathlib import Path
from monai.data import partition_dataset
import logging
from typing import Dict, List, Tuple, Optional
from scipy import ndimage
import warnings
import time

warnings.filterwarnings("ignore")

# Setup logging with memory monitoring
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def log_memory_usage():
    """Log current memory usage"""
    try:
        import psutil

        process = psutil.Process()
        memory_info = process.memory_info()
        memory_mb = memory_info.rss / 1024 / 1024
        logger.info(f"Current memory usage: {memory_mb:.1f} MB")
        return memory_mb
    except ImportError:
        logger.debug("psutil not available, skipping memory monitoring")
        return 0


# Memory optimization settings
MAX_MEMORY_GB = 1.5  # Maximum memory usage in GB
CHUNK_SIZE = 100  # Process files in chunks to manage memory


def get_lung_mask_bbox(
    label_data: np.ndarray, margin: int = 5
) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    """
    Calculate bounding box around lung mask with margin

    Args:
        label_data: 3D label array (lung mask)
        margin: Margin to add around the bounding box

    Returns:
        Tuple of (z_range, y_range, x_range) for cropping
    """
    # Find foreground voxels (lung = 1)
    foreground_mask = label_data > 0

    if not np.any(foreground_mask):
        logger.warning("No foreground voxels found, using full image")
        return (slice(None), slice(None), slice(None))

    # Get bounding box coordinates
    coords = np.where(foreground_mask)
    z_min, z_max = coords[0].min(), coords[0].max()
    y_min, y_max = coords[1].min(), coords[1].max()
    x_min, x_max = coords[2].min(), coords[2].max()

    # Add margin
    z_min = max(0, z_min - margin)
    z_max = min(label_data.shape[0], z_max + margin + 1)
    y_min = max(0, y_min - margin)
    y_max = min(label_data.shape[1], y_max + margin + 1)
    x_min = max(0, x_min - margin)
    x_max = min(label_data.shape[2], x_max + margin + 1)

    return (slice(z_min, z_max), slice(y_min, y_max), slice(x_min, x_max))


def crop_to_bbox(
    image_data: np.ndarray, label_data: np.ndarray, bbox: Tuple[slice, slice, slice]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Crop image and label to bounding box

    Args:
        image_data: 3D image array
        label_data: 3D label array
        bbox: Bounding box as tuple of slices

    Returns:
        Cropped image and label arrays
    """
    cropped_image = image_data[bbox]
    cropped_label = label_data[bbox]

    return cropped_image, cropped_label


def convert_data_type(data: np.ndarray, target_type: str = "uint16") -> np.ndarray:
    """
    Convert data type while preserving information

    Args:
        data: Input array
        target_type: Target data type ('uint16' or 'int16')

    Returns:
        Converted array
    """
    if target_type == "uint16":
        # Scale to uint16 range [0, 65535]
        data_min, data_max = data.min(), data.max()
        if data_max > data_min:
            scaled = (data - data_min) / (data_max - data_min) * 65535
            return scaled.astype(np.uint16)
        else:
            return np.zeros_like(data, dtype=np.uint16)

    elif target_type == "int16":
        # Scale to int16 range [-32768, 32767]
        data_min, data_max = data.min(), data.max()
        if data_max > data_min:
            scaled = (data - data_min) / (data_max - data_min) * 65535 - 32768
            return scaled.astype(np.int16)
        else:
            return np.zeros_like(data, dtype=np.int16)

    else:
        raise ValueError(f"Unsupported target type: {target_type}")


def extract_image_properties(
    img_data: np.ndarray, spacing: List[float] = None, origin: List[float] = None
) -> Dict:
    """
    Extract important image properties for .pkl file with memory efficiency

    Args:
        img_data: Image data array
        spacing: Voxel spacing (if available)
        origin: Image origin (if available)

    Returns:
        Dictionary with image properties
    """
    properties = {
        "spacing": spacing if spacing is not None else [1.0, 1.0, 1.0],
        "origin": origin if origin is not None else [0.0, 0.0, 0.0],
        "direction": [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],  # Default identity matrix
        "original_shape": img_data.shape,
        "original_dtype": str(img_data.dtype),
        "voxel_size": 1.0,
    }

    return properties


def calculate_foreground_stats(
    label_data: np.ndarray, class_labels: List[int] = None
) -> Dict:
    """
    Calculate foreground statistics for dynamic batch sampling

    Args:
        label_data: 3D label array
        class_labels: List of class labels to analyze

    Returns:
        Dictionary with foreground statistics
    """
    if class_labels is None:
        class_labels = [1]  # Default to lung class

    stats = {
        "total_voxels": int(np.prod(label_data.shape)),
        "foreground_voxels": {},
        "foreground_ratio": {},
        "class_locations": {},
    }

    for class_label in class_labels:
        # Count voxels for each class
        class_mask = label_data == class_label
        class_voxels = int(np.sum(class_mask))

        stats["foreground_voxels"][class_label] = class_voxels
        stats["foreground_ratio"][class_label] = float(
            class_voxels / stats["total_voxels"]
        )

        # Store locations for dynamic sampling
        if class_voxels > 0:
            class_locations = np.where(class_mask)
            stats["class_locations"][class_label] = {
                "z_coords": class_locations[0].tolist(),
                "y_coords": class_locations[1].tolist(),
                "x_coords": class_locations[2].tolist(),
            }
        else:
            stats["class_locations"][class_label] = {
                "z_coords": [],
                "y_coords": [],
                "x_coords": [],
            }

    return stats


def create_nnunet_dataset_json(
    output_dir, train_files, val_files, enable_cropping=False, data_type="uint16"
):
    """
    Create nnUNet-compatible dataset.json file

    Args:
        output_dir: Output directory
        train_files: List of training file pairs
        val_files: List of validation file pairs
        enable_cropping: Whether cropping is enabled (affects tensorImageSize)
        data_type: Target data type for conversion

    Returns:
        Dataset JSON configuration
    """
    dataset_json = {
        "name": "LungLIDC",
        "description": "LIDC-IDRI lung CT dataset for nnUNet training",
        "reference": "LIDC-IDRI",
        "licence": "CC BY 3.0",
        "release": "1.0",
        "tensorImageSize": "3D" if enable_cropping else "3D",
        "modality": {"0": "CT"},
        "labels": {"0": "background", "1": "lung"},
        "numTraining": len(train_files),
        "numTest": 0,
        "training": train_files,
        "test": [],
        "validation": val_files,
        "preprocessing": {
            "cropping": enable_cropping,
            "data_type": data_type,
            "description": (
                "Foreground-based cropping with uint16/int16 conversion"
                if enable_cropping
                else "No preprocessing"
            ),
        },
    }

    return dataset_json


def process_single_case(
    img_path: str,
    lbl_path: str,
    output_dir: Path,
    case_id: str,
    target_spacing: Optional[List[float]] = None,
    data_type: str = "uint16",
) -> Dict:
    """
    Process a single case with aggressive memory optimization and immediate cleanup

    Args:
        img_path: Path to image file
        lbl_path: Path to label file
        output_dir: Output directory for cropped data
        case_id: Unique case identifier
        target_spacing: Target spacing for resampling (optional)
        data_type: Target data type for conversion

    Returns:
        Dictionary with processing results and metadata
    """
    try:
        logger.info(f"Processing case: {case_id}")

        # Monitor memory before processing
        memory_before = log_memory_usage()

        # Load image and label with immediate cleanup
        img_nii = nib.load(img_path)
        lbl_nii = nib.load(lbl_path)

        # Get data and immediately delete nifti objects
        img_data = img_nii.get_fdata()
        lbl_data = lbl_nii.get_fdata().astype(np.uint8)

        # Clear nifti objects immediately to free memory
        del img_nii, lbl_nii
        gc.collect()

        logger.info(f"Original image shape: {img_data.shape}, dtype: {img_data.dtype}")
        logger.info(f"Original label shape: {lbl_data.shape}, dtype: {lbl_data.dtype}")

        # Extract original properties with spacing info from nifti if available
        try:
            # Try to get spacing from nifti header if we have access to original file
            temp_nii = nib.load(img_path)
            header = temp_nii.header
            affine = temp_nii.affine
            spacing = [float(header["pixdim"][i]) for i in range(1, 4)]
            origin = [float(affine[i, 3]) for i in range(3)]
            del temp_nii  # Immediately delete temp nifti object
            gc.collect()
        except:
            spacing = None
            origin = None

        # Extract original properties
        original_properties = extract_image_properties(img_data, spacing, origin)

        # Calculate foreground bounding box
        bbox = get_lung_mask_bbox(lbl_data, margin=5)
        logger.info(f"Calculated bounding box: z={bbox[0]}, y={bbox[1]}, x={bbox[2]}")

        # Crop to bounding box
        cropped_img, cropped_lbl = crop_to_bbox(img_data, lbl_data, bbox)
        logger.info(f"Cropped image shape: {cropped_img.shape}")
        logger.info(f"Cropped label shape: {cropped_lbl.shape}")

        # Immediate cleanup of original data
        del img_data, lbl_data
        gc.collect()

        # Convert data type
        converted_img = convert_data_type(cropped_img, data_type)
        logger.info(f"Converted image dtype: {converted_img.dtype}")

        # Calculate foreground statistics
        fg_stats = calculate_foreground_stats(cropped_lbl, class_labels=[0, 1])

        # Prepare metadata for .pkl file
        cropped_properties = {
            "original_properties": original_properties,
            "crop_bbox": [(bbox[i].start, bbox[i].stop) for i in range(3)],
            "size_after_cropping": cropped_img.shape,
            "spacing_after_cropping": original_properties[
                "spacing"
            ],  # Keep original spacing
            "foreground_statistics": fg_stats,
            "data_type": data_type,
            "case_id": case_id,
        }

        # Save cropped data as .npz with memory-efficient approach
        npz_path = output_dir / f"{case_id}.npz"
        np.savez_compressed(
            npz_path, data=converted_img, seg=cropped_lbl.astype(np.uint8)
        )
        logger.info(f"Saved cropped data: {npz_path}")

        # Save properties as .pkl
        pkl_path = output_dir / f"{case_id}.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(cropped_properties, f)
        logger.info(f"Saved properties: {pkl_path}")

        # Aggressive memory cleanup - explicit deletion and immediate garbage collection
        del (
            cropped_img,
            cropped_lbl,
            converted_img,
            cropped_properties,
            original_properties,
            fg_stats,
            bbox,
        )
        gc.collect()

        # Force garbage collection and brief pause for memory cleanup
        gc.collect()
        time.sleep(0.1)  # Brief pause for memory cleanup

        # Monitor memory after processing
        memory_after = log_memory_usage()
        memory_used = memory_after - memory_before
        logger.info(f"Memory used for case {case_id}: {memory_used:.1f} MB")

        return {
            "case_id": case_id,
            "status": "success",
            "original_shape": img_data.shape if "img_data" in locals() else None,
            "cropped_shape": (
                cropped_properties["size_after_cropping"]
                if "cropped_properties" in locals()
                else None
            ),
            "npz_path": str(npz_path),
            "pkl_path": str(pkl_path),
            "memory_used_mb": memory_used,
        }

    except Exception as e:
        logger.error(f"Failed to process case {case_id}: {e}")
        # Ensure cleanup even on error
        gc.collect()
        return {"case_id": case_id, "status": "failed", "error": str(e)}


def create_segmentation_properties(output_dir: Path, all_stats: List[Dict]) -> None:
    """
    Create segmentation_properties.pkl for dynamic batch sampling

    Args:
        output_dir: Output directory
        all_stats: List of foreground statistics from all cases
    """
    try:
        # Aggregate statistics across all cases
        total_foreground_voxels = {0: 0, 1: 0}  # background, lung
        total_voxels = 0
        all_class_locations = {0: [], 1: []}

        for stats in all_stats:
            if "foreground_stats" in stats:
                fg_stats = stats["foreground_stats"]
                total_voxels += fg_stats["total_voxels"]

                for class_label in [0, 1]:
                    if class_label in fg_stats["foreground_voxels"]:
                        total_foreground_voxels[class_label] += fg_stats[
                            "foreground_voxels"
                        ][class_label]

                    if class_label in fg_stats["class_locations"]:
                        class_locs = fg_stats["class_locations"][class_label]
                        if class_locs["z_coords"]:  # Only if not empty
                            all_class_locations[class_label].append(
                                {"case_id": stats["case_id"], "locations": class_locs}
                            )

        # Create segmentation properties
        segmentation_props = {
            "class_locations": all_class_locations,
            "foreground_voxels": total_foreground_voxels,
            "total_voxels": total_voxels,
            "class_ratios": {
                class_label: (
                    float(total_foreground_voxels[class_label] / total_voxels)
                    if total_voxels > 0
                    else 0.0
                )
                for class_label in [0, 1]
            },
            "num_cases": len(all_stats),
        }

        # Save segmentation properties
        seg_props_path = output_dir / "segmentation_props.pkl"
        with open(seg_props_path, "wb") as f:
            pickle.dump(segmentation_props, f)

        logger.info(f"Saved segmentation properties: {seg_props_path}")
        logger.info(
            f"Class ratios - Background: {segmentation_props['class_ratios'][0]:.4f}, Lung: {segmentation_props['class_ratios'][1]:.4f}"
        )

    except Exception as e:
        logger.error(f"Failed to create segmentation properties: {e}")


def process_cases_in_chunks(
    data_pairs: List[Dict], output_dir: Path, chunk_size: int = 50
) -> List[Dict]:
    """
    Process cases in chunks to manage memory usage

    Args:
        data_pairs: List of image-label pairs
        output_dir: Output directory for cropped data
        chunk_size: Number of cases to process per chunk

    Returns:
        List of processing results
    """
    all_results = []
    total_chunks = (len(data_pairs) + chunk_size - 1) // chunk_size
    total_memory_used = 0

    logger.info(
        f"Processing {len(data_pairs)} cases in {total_chunks} chunks of {chunk_size}"
    )
    logger.info(f"Maximum memory limit: {MAX_MEMORY_GB}GB")

    for chunk_idx in range(total_chunks):
        start_idx = chunk_idx * chunk_size
        end_idx = min((chunk_idx + 1) * chunk_size, len(data_pairs))
        chunk_pairs = data_pairs[start_idx:end_idx]

        logger.info(
            f"Processing chunk {chunk_idx + 1}/{total_chunks} (cases {start_idx}-{end_idx-1})"
        )

        # Monitor memory before chunk
        chunk_memory_before = log_memory_usage()

        for i, pair in enumerate(chunk_pairs):
            case_idx = start_idx + i
            case_id = f"lidc_{case_idx:03d}"

            result = process_single_case(
                pair["image"], pair["label"], output_dir, case_id
            )

            all_results.append(result)

            # Force garbage collection after every single case for maximum memory efficiency
            gc.collect()

            # Additional memory check every 5 cases
            if (i + 1) % 5 == 0:
                current_memory = log_memory_usage()

                # Check if we're approaching memory limit
                if current_memory > MAX_MEMORY_GB * 1024:  # Convert GB to MB
                    logger.warning(
                        f"Memory usage ({current_memory:.1f} MB) approaching limit ({MAX_MEMORY_GB}GB)"
                    )
                    logger.warning("Forcing aggressive garbage collection...")
                    gc.collect()
                    time.sleep(0.5)  # Reduced pause time for faster processing

            # Brief pause every case to allow memory cleanup
            time.sleep(0.05)

        # Force aggressive garbage collection after each chunk
        gc.collect()
        gc.collect()  # Double garbage collection for thorough cleanup

        # Monitor memory after chunk
        chunk_memory_after = log_memory_usage()
        chunk_memory_used = chunk_memory_after - chunk_memory_before
        total_memory_used += chunk_memory_used

        logger.info(f"Chunk {chunk_idx + 1}/{total_chunks} completed")
        logger.info(f"Memory used for this chunk: {chunk_memory_used:.1f} MB")
        logger.info(f"Total memory used so far: {total_memory_used:.1f} MB")

        # Longer pause between chunks for complete memory cleanup
        time.sleep(1.0)

    logger.info(f"All chunks completed. Total memory used: {total_memory_used:.1f} MB")
    return all_results


def convert_to_nnunet_format(
    data_dir, output_dir, enable_cropping=True, data_type="uint16", chunk_size=50
):
    """
    Convert LIDC-IDRI data to nnUNet-3D format with advanced preprocessing

    Args:
        data_dir: Input directory containing NIfTI files
        output_dir: Output directory for nnUNet format
        enable_cropping: Enable foreground-based cropping
        data_type: Target data type for conversion (uint16/int16)
        chunk_size: Number of cases to process per chunk for memory management
    """
    data_path = Path(data_dir)
    output_path = Path(output_dir)

    # Create nnUNet directory structure
    images_tr_dir = output_path / "imagesTr"
    labels_tr_dir = output_path / "labelsTr"
    images_ts_dir = output_path / "imagesTs"
    cropped_data_dir = output_path / "cropped_data"  # For .npz and .pkl files

    images_tr_dir.mkdir(parents=True, exist_ok=True)
    labels_tr_dir.mkdir(parents=True, exist_ok=True)
    images_ts_dir.mkdir(parents=True, exist_ok=True)
    cropped_data_dir.mkdir(parents=True, exist_ok=True)

    # Get sorted lists of image and label files
    images_tr_path = data_path / "imagesTr"
    labels_tr_path = data_path / "labelsTr"

    if not images_tr_path.exists():
        logger.error(f"Images directory not found: {images_tr_path}")
        return False

    if not labels_tr_path.exists():
        logger.error(f"Labels directory not found: {labels_tr_path}")
        return False

    images = sorted([f for f in images_tr_path.glob("*.nii.gz")])
    labels = sorted([f for f in labels_tr_path.glob("*.nii.gz")])

    if len(images) != len(labels):
        logger.error(f"Mismatch: {len(images)} images vs {len(labels)} labels")
        return False

    if len(images) == 0:
        logger.error("No image files found")
        return False

    logger.info(f"Found {len(images)} image-label pairs")

    # Enable cropping if requested
    if enable_cropping:
        logger.info("Enabling foreground-based cropping...")
        logger.info(
            f"Processing cases in chunks of {chunk_size} for memory management..."
        )

        # Create data pairs for cropping processing
        data_pairs = []
        for img_path, lbl_path in zip(images, labels):
            # Verify filename correspondence
            img_name = img_path.stem.replace(".nii", "")
            lbl_name = lbl_path.stem.replace(".nii", "")

            if img_name.replace("_0000", "") != lbl_name.replace("_0000", ""):
                logger.warning(f"Filename mismatch: {img_name} vs {lbl_name}")

            data_pairs.append({"image": str(img_path), "label": str(lbl_path)})

        # Process cases with cropping and advanced preprocessing
        all_results = process_cases_in_chunks(data_pairs, cropped_data_dir, chunk_size)

        # Filter successful results
        successful_results = [r for r in all_results if r["status"] == "success"]
        failed_results = [r for r in all_results if r["status"] == "failed"]

        logger.info(f"Successfully processed: {len(successful_results)} cases")
        logger.info(f"Failed cases: {len(failed_results)}")

        if failed_results:
            logger.warning("Failed cases:")
            for result in failed_results[:5]:  # Show first 5 failures
                logger.warning(
                    f"  {result['case_id']}: {result.get('error', 'Unknown error')}"
                )

        # Create segmentation properties for dynamic batch sampling
        if successful_results:
            create_segmentation_properties(cropped_data_dir, successful_results)

            # Create dataset.json with cropped data paths
            train_pairs = []
            val_pairs = []

            # Partition successful results (80% train, 20% validation)
            train_size = int(0.8 * len(successful_results))
            train_results = successful_results[:train_size]
            val_results = successful_results[train_size:]

            logger.info(f"Training set: {len(train_results)} samples")
            logger.info(f"Validation set: {len(val_results)} samples")

            # Create training file list with .npz paths
            for result in train_results:
                case_id = result["case_id"]
                train_pairs.append(
                    {
                        "image": f"./cropped_data/{case_id}.npz",
                        "label": f"./cropped_data/{case_id}.npz",
                    }
                )

            # Create validation file list with .npz paths
            for result in val_results:
                case_id = result["case_id"]
                val_pairs.append(
                    {
                        "image": f"./cropped_data/{case_id}.npz",
                        "label": f"./cropped_data/{case_id}.npz",
                    }
                )

            # Create dataset.json with cropped data
            dataset_json = create_nnunet_dataset_json(
                output_path,
                train_pairs,
                val_pairs,
                enable_cropping=True,
                data_type=data_type,
            )

            # Update dataset.json with additional preprocessing info
            dataset_json.update(
                {
                    "preprocessing": {
                        "cropping_enabled": True,
                        "data_type": data_type,
                        "description": "Foreground-based cropping with lung mask bounding box expansion",
                        "chunk_size": chunk_size,
                        "memory_limit_gb": MAX_MEMORY_GB,
                    },
                    "cropped_data_dir": "cropped_data",
                    "file_extension": ".npz",
                    "total_memory_used_mb": sum(
                        result.get("memory_used_mb", 0) for result in successful_results
                    ),
                }
            )

            # Save dataset.json
            json_path = output_path / "dataset.json"
            with open(json_path, "w") as f:
                json.dump(dataset_json, f, indent=2)

            logger.info(f"Dataset conversion completed successfully!")
            logger.info(f"Total cases processed: {len(successful_results)}")
            logger.info(f"Training cases: {len(train_pairs)}")
            logger.info(f"Validation cases: {len(val_pairs)}")

            logger.info(f"Cropped data saved to: {cropped_data_dir}")
            logger.info(
                f"Segmentation properties saved to: {cropped_data_dir / 'segmentation_props.pkl'}"
            )
            logger.info(
                f"Memory optimization: {MAX_MEMORY_GB}GB limit, {chunk_size} cases per chunk"
            )
            logger.info(
                f"Total memory used during processing: {sum(result.get('memory_used_mb', 0) for result in successful_results):.1f} MB"
            )
            logger.info(f"nnUNet dataset structure created at: {output_dir}")
            logger.info(f"Dataset.json saved with preprocessing metadata")

            return True

        else:
            logger.error("No cases were successfully processed!")
            return False

    else:
        # Original non-cropping conversion (backward compatibility)
        logger.info("Using original conversion without cropping...")

    # Create data pairs for partitioning
    data_pairs = []
    for img_path, lbl_path in zip(images, labels):
        # Verify filename correspondence
        img_name = img_path.stem.replace(".nii", "")
        lbl_name = lbl_path.stem.replace(".nii", "")

        if img_name.replace("_0000", "") != lbl_name.replace("_0000", ""):
            logger.warning(f"Filename mismatch: {img_name} vs {lbl_name}")

        data_pairs.append({"image": str(img_path), "label": str(lbl_path)})

        # Partition dataset (80% train, 20% validation)
        train_pairs, val_pairs = partition_dataset(
            data_pairs, ratios=[0.8, 0.2], shuffle=True, seed=42
        )

    logger.info(f"Training set: {len(train_pairs)} samples")
    logger.info(f"Validation set: {len(val_pairs)} samples")

    # Convert to nnUNet format with relative paths
    train_files = []
    val_files = []

    # Process training files
    for i, pair in enumerate(train_pairs):
        img_src = Path(pair["image"])
        lbl_src = Path(pair["label"])

        # nnUNet naming convention: patient_identifier_0000.nii.gz
        patient_id = f"lidc_{i:03d}"
        img_dst = images_tr_dir / f"{patient_id}_0000.nii.gz"
        lbl_dst = labels_tr_dir / f"{patient_id}.nii.gz"

        try:
            # Copy and convert images (ensure they are in correct format)
            img_nii = nib.load(str(img_src))
            nib.save(img_nii, str(img_dst))

            # Copy and convert labels
            lbl_nii = nib.load(str(lbl_src))
            nib.save(lbl_nii, str(lbl_dst))

            # Immediate memory cleanup after processing each file
            del img_nii, lbl_nii
            gc.collect()

            # Add to training list with relative paths
            train_files.append(
                {
                    "image": f"./imagesTr/{img_dst.name}",
                    "label": f"./labelsTr/{lbl_dst.name}",
                }
            )

            logger.info(f"Processed training: {patient_id}")

            # Brief pause for memory cleanup
            time.sleep(0.01)

        except Exception as e:
            logger.error(f"Failed to process {patient_id}: {e}")
            continue

    # Process validation files
    for i, pair in enumerate(val_pairs):
        img_src = Path(pair["image"])
        lbl_src = Path(pair["label"])

        # Continue numbering from training set
        patient_id = f"lidc_{len(train_pairs) + i:03d}"
        img_dst = images_tr_dir / f"{patient_id}_0000.nii.gz"
        lbl_dst = labels_tr_dir / f"{patient_id}.nii.gz"

        try:
            # Copy and convert images
            img_nii = nib.load(str(img_src))
            nib.save(img_nii, str(img_dst))

            # Copy and convert labels
            lbl_nii = nib.load(str(lbl_src))
            nib.save(lbl_nii, str(lbl_dst))

            # Immediate memory cleanup after processing each file
            del img_nii, lbl_nii
            gc.collect()

            # Add to validation list with relative paths
            val_files.append(
                {
                    "image": f"./imagesTr/{img_dst.name}",
                    "label": f"./labelsTr/{lbl_dst.name}",
                }
            )

            logger.info(f"Processed validation: {patient_id}")

            # Brief pause for memory cleanup
            time.sleep(0.01)

        except Exception as e:
            logger.error(f"Failed to process {patient_id}: {e}")
            continue

    # Force garbage collection before final operations
    gc.collect()

    # Create dataset.json with relative paths
    dataset_json = create_nnunet_dataset_json(output_path, train_files, val_files)

    # Save dataset.json
    json_path = output_path / "dataset.json"
    with open(json_path, "w") as f:
        json.dump(dataset_json, f, indent=2)

    logger.info(f"Dataset.json saved to: {json_path}")
    logger.info(f"nnUNet dataset created successfully!")
    logger.info(f"Total training samples: {len(train_files)}")
    logger.info(f"Total validation samples: {len(val_files)}")

    # Final memory cleanup
    gc.collect()

    return True


def main():
    """
    Main function using relative paths from script location
    """
    # Use relative path from script location
    script_dir = Path(__file__).parent.parent.parent.parent  # Go up to Zig-RiR root

    # Input directory: preprocessed LIDC-IDRI data
    data_dir = script_dir / "data" / "lung3d"

    # Output directory: nnUNet-3D format
    output_dir = script_dir / "data" / "lung3d_nnunet"

    logger.info("Starting LIDC-IDRI to nnUNet-3D conversion...")
    logger.info(f"Input data directory: {data_dir}")
    logger.info(f"Output nnUNet directory: {output_dir}")

    # Check if input data exists
    if not data_dir.exists():
        logger.error(f"Input data directory not found: {data_dir}")
        logger.error("Please run preprocess_lidc_3d.py first to generate the data")
        return

    # Convert to nnUNet format with advanced preprocessing
    logger.info("Running advanced conversion with foreground cropping...")
    success = convert_to_nnunet_format(
        data_dir,
        output_dir,
        enable_cropping=True,  # Enable foreground-based cropping
        data_type="uint16",  # Convert to uint16
        chunk_size=50,  # Process 50 cases per chunk for memory management
    )

    if success:
        logger.info("Advanced conversion completed successfully!")
        logger.info(f"nnUNet dataset location: {output_dir}")
        logger.info(f"Dataset JSON: {output_dir / 'dataset.json'}")
        logger.info(f"Cropped data: {output_dir / 'cropped_data'}")
        logger.info(
            f"Segmentation properties: {output_dir / 'cropped_data' / 'segmentation_props.pkl'}"
        )

        # Show final structure
        logger.info("\nFinal dataset structure:")
        for path in ["imagesTr", "labelsTr", "imagesTs", "cropped_data"]:
            dir_path = output_dir / path
            if dir_path.exists():
                if path == "cropped_data":
                    npz_count = len(list(dir_path.glob("*.npz")))
                    pkl_count = len(list(dir_path.glob("*.pkl")))
                    logger.info(
                        f"  {path}/: {npz_count} .npz files, {pkl_count} .pkl files"
                    )
                else:
                    file_count = len(list(dir_path.glob("*.nii.gz")))
                    logger.info(f"  {path}/: {file_count} files")

        logger.info("\nMemory usage optimization:")
        logger.info(f"- Maximum memory limit: {MAX_MEMORY_GB}GB")
        logger.info(f"- Chunk processing size: 50 cases per chunk")
        logger.info(
            f"- Garbage collection: Enabled after every single case and each chunk"
        )
        logger.info(f"- Memory cleanup: Immediate deletion of large objects after use")
        logger.info(f"- Processing pause: Brief delays for memory release")

    else:
        logger.error("Advanced conversion failed!")
        logger.info("Falling back to original conversion method...")

        # Fallback to original method
        success = convert_to_nnunet_format(data_dir, output_dir, enable_cropping=False)

        if success:
            logger.info("Fallback conversion completed successfully!")
        else:
            logger.error("Fallback conversion also failed!")


if __name__ == "__main__":
    main()
