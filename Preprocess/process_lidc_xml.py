#!/usr/bin/env python3
"""
LIDC-IDRI XML Processing Script
Based on the reference code to process LIDC-IDRI XML annotation files
"""

import os
import json
import numpy as np
import pandas as pd
from lxml import etree
from pathlib import Path
from tqdm import tqdm
from skimage.morphology import binary_closing, ball
from skimage.draw import polygon
import warnings

warnings.filterwarnings("ignore")


def parse_lidc_xml(xml_path):
    """
    Parse a single LIDC-IDRI XML file and extract nodule information
    """
    try:
        # Parse XML
        tree = etree.parse(xml_path)
        root = tree.getroot()

        # Define namespace
        ns = {"nih": "http://www.nih.gov"}

        # Extract study and series information
        series_uid_elem = root.xpath("//nih:SeriesInstanceUid", namespaces=ns)
        study_uid_elem = root.xpath("//nih:StudyInstanceUID", namespaces=ns)

        series_uid = series_uid_elem[0].text if series_uid_elem else None
        study_uid = study_uid_elem[0].text if study_uid_elem else None

        # Extract patient ID from file path
        patient_id = (
            xml_path.parent.name if xml_path.parent.name.isdigit() else xml_path.stem
        )

        # Debug: Check XML structure - look for both CT and CXR reading sessions
        reading_sessions = root.xpath("//nih:readingSession", namespaces=ns)
        cxr_reading_sessions = root.xpath("//nih:CXRreadingSession", namespaces=ns)

        if not reading_sessions and not cxr_reading_sessions:
            print(f"No reading sessions found in {xml_path}")
            return None

        # Skip CXR files as they lack 3D information needed for volumetric analysis
        if cxr_reading_sessions and not reading_sessions:
            print(f"Skipping CXR file (no 3D information): {xml_path}")
            return None

        # Use CT reading sessions if available
        if not reading_sessions:
            reading_sessions = cxr_reading_sessions

        # Extract nodules - only process CT format (CXR lacks 3D information)
        nodules = []
        for session in reading_sessions:
            nodule_elements = session.xpath(".//nih:unblindedReadNodule", namespaces=ns)

            for nodule in nodule_elements:
                nodule_info = extract_nodule_info(nodule, ns)
                if nodule_info:
                    nodules.append(nodule_info)

        # Extract non-nodules
        non_nodules = []
        for session in reading_sessions:
            non_nodule_elements = session.xpath(".//nih:nonNodule", namespaces=ns)
            for non_nodule in non_nodule_elements:
                non_nodule_info = extract_non_nodule_info(non_nodule, ns)
                if non_nodule_info:
                    non_nodules.append(non_nodule_info)

        return {
            "patient_id": patient_id,
            "series_uid": series_uid,
            "study_uid": study_uid,
            "nodules": nodules,
            "non_nodules": non_nodules,
            "xml_file": str(xml_path),
            "total_nodules": len(nodules),
            "total_non_nodules": len(non_nodules),
        }

    except Exception as e:
        print(f"Error parsing {xml_path}: {e}")
        return None


def extract_nodule_info(nodule_element, ns):
    """
    Extract information from a single nodule element
    """
    try:
        nodule_id = (
            nodule_element.xpath(".//nih:noduleID", namespaces=ns)[0].text
            if nodule_element.xpath(".//nih:noduleID", namespaces=ns)
            else None
        )

        # Extract characteristics if available
        characteristics = {}
        char_elem = nodule_element.xpath(".//nih:characteristics", namespaces=ns)
        if char_elem:
            for char in [
                "subtlety",
                "internalStructure",
                "calcification",
                "sphericity",
                "margin",
                "lobulation",
                "spiculation",
                "texture",
                "malignancy",
            ]:
                val = char_elem[0].xpath(f".//nih:{char}", namespaces=ns)
                if val:
                    characteristics[char] = int(val[0].text)

        # Extract ROIs (regions of interest)
        rois = []
        for roi in nodule_element.xpath(".//nih:roi", namespaces=ns):
            roi_info = extract_roi_info(roi, ns)
            if roi_info:
                rois.append(roi_info)

        return {
            "nodule_id": nodule_id,
            "characteristics": characteristics,
            "rois": rois,
        }

    except Exception as e:
        print(f"Error extracting nodule info: {e}")
        return None


def extract_non_nodule_info(non_nodule_element, ns):
    """
    Extract information from a single non-nodule element
    """
    try:
        non_nodule_id = (
            non_nodule_element.xpath(".//nih:nonNoduleID", namespaces=ns)[0].text
            if non_nodule_element.xpath(".//nih:nonNoduleID", namespaces=ns)
            else None
        )

        # Extract locus (single point marker)
        locus = None
        locus_elem = non_nodule_element.xpath(".//nih:locus", namespaces=ns)
        if locus_elem:
            x_coord = locus_elem[0].xpath(".//nih:xCoord", namespaces=ns)
            y_coord = locus_elem[0].xpath(".//nih:yCoord", namespaces=ns)
            if x_coord and y_coord:
                locus = {"x": int(x_coord[0].text), "y": int(y_coord[0].text)}

        # Extract Z position and SOP UID
        z_pos = non_nodule_element.xpath(".//nih:imageZposition", namespaces=ns)
        sop_uid = non_nodule_element.xpath(".//nih:imageSOP_UID", namespaces=ns)

        return {
            "non_nodule_id": non_nodule_id,
            "locus": locus,
            "z_position": float(z_pos[0].text) if z_pos else None,
            "sop_uid": sop_uid[0].text if sop_uid else None,
        }

    except Exception as e:
        print(f"Error extracting non-nodule info: {e}")
        return None


def extract_roi_info(roi_element, ns):
    """
    Extract ROI information including edge maps
    """
    try:
        # Extract Z position and SOP UID
        z_pos = roi_element.xpath(".//nih:imageZposition", namespaces=ns)
        sop_uid = roi_element.xpath(".//nih:imageSOP_UID", namespaces=ns)
        inclusion = roi_element.xpath(".//nih:inclusion", namespaces=ns)

        # Extract edge maps (contour points)
        edge_maps = []
        for edge_map in roi_element.xpath(".//nih:edgeMap", namespaces=ns):
            x_coord = edge_map.xpath(".//nih:xCoord", namespaces=ns)
            y_coord = edge_map.xpath(".//nih:yCoord", namespaces=ns)
            if x_coord and y_coord:
                edge_maps.append({"x": int(x_coord[0].text), "y": int(y_coord[0].text)})

        return {
            "z_position": float(z_pos[0].text) if z_pos else None,
            "sop_uid": sop_uid[0].text if sop_uid else None,
            "inclusion": inclusion[0].text if inclusion else None,
            "edge_maps": edge_maps,
        }

    except Exception as e:
        print(f"Error extracting ROI info: {e}")
        return None


def create_3d_mask(nodule_data, image_shape=(512, 512, 100)):
    """
    Create a 3D mask from nodule edge maps
    """
    try:
        mask = np.zeros(image_shape, dtype=np.uint8)

        # Group ROIs by Z position
        z_groups = {}
        for roi in nodule_data["rois"]:
            z_pos = roi["z_position"]
            if z_pos not in z_groups:
                z_groups[z_pos] = []
            z_groups[z_pos].append(roi)

        # Create mask for each Z position
        for z_pos, rois in z_groups.items():
            # Convert Z position to slice index (assuming 1mm spacing)
            z_idx = int(round(z_pos))
            if 0 <= z_idx < image_shape[2]:
                # Create 2D mask for this slice
                slice_mask = np.zeros((image_shape[0], image_shape[1]), dtype=np.uint8)

                for roi in rois:
                    if len(roi["edge_maps"]) >= 3:  # Need at least 3 points for polygon
                        x_coords = [point["x"] for point in roi["edge_maps"]]
                        y_coords = [point["y"] for point in roi["edge_maps"]]

                        # Fill polygon
                        rr, cc = polygon(y_coords, x_coords, shape=slice_mask.shape)
                        slice_mask[rr, cc] = 1

                mask[:, :, z_idx] = slice_mask

        # Apply morphological closing to fill gaps
        if np.any(mask):
            mask = binary_closing(mask, ball(2))

        return mask.astype(np.uint8)

    except Exception as e:
        print(f"Error creating 3D mask: {e}")
        return None


def process_all_xml_files(xml_root_dir, output_dir):
    """
    Process all XML files in the directory tree
    """
    xml_root = Path(xml_root_dir)
    output_path = Path(output_dir)

    # Create output directories
    out_img = output_path / "imagesTr"
    out_lab = output_path / "labelsTr"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lab.mkdir(parents=True, exist_ok=True)

    # Find all XML files
    xml_files = list(xml_root.rglob("*.xml"))
    print(f"Found {len(xml_files)} XML files")

    records = []
    successful_files = 0
    total_nodules = 0

    for xml_file in tqdm(xml_files, desc="Processing XML files"):
        # Parse XML
        result = parse_lidc_xml(xml_file)
        if not result:
            continue

        if not result["nodules"]:
            # Debug: Show what was found
            print(
                f"No nodules found in {xml_file.name} - found {result['total_non_nodules']} non-nodules"
            )
            continue

        successful_files += 1
        total_nodules += len(result["nodules"])

        # Create mask from nodule ROIs
        for i, nodule in enumerate(result["nodules"]):
            mask3d = create_3d_mask(nodule, image_shape=(512, 512, 100))
            if mask3d is not None and np.any(mask3d):
                # Save mask as NIfTI file
                patient_id = result["patient_id"]
                mask_file = out_lab / f"{patient_id}_nodule_{i+1}.nii.gz"
                # Simple NIfTI save (you may need nibabel for proper format)
                np.save(str(mask_file).replace(".nii.gz", ".npy"), mask3d)

                # Add to records
                records.append(
                    {
                        "patient_id": patient_id,
                        "series_uid": result["series_uid"],
                        "study_uid": result["study_uid"],
                        "nodule_id": nodule["nodule_id"],
                        "mask_file": str(mask_file).replace(".nii.gz", ".npy"),
                        "xml_file": result["xml_file"],
                        "nodule_characteristics": json.dumps(nodule["characteristics"]),
                        "total_slices": int(np.sum(np.any(mask3d, axis=(0, 1)))),
                        "mask_volume": int(np.sum(mask3d)),
                    }
                )

    # Save dataset information
    if records:
        df = pd.DataFrame(records)
        df.to_csv(output_path / "dataset.csv", index=False)
        print(
            f"Successfully processed {len(records)} patients from {successful_files} XML files"
        )
    else:
        print(
            f"No nodules found. Processed {successful_files} files successfully, but no valid nodules detected."
        )
        print("Check if XML files contain nodule annotations in the expected format.")

    return records


def main():
    """
    Main function to process LIDC-IDRI XML files
    """
    # Use relative paths from script location
    script_dir = Path(
        __file__
    ).parent.parent.parent.parent  # Go up one more level to Zig-RiR root
    xml_root_dir = str(script_dir / "training" / "LIDC-IDRI")
    output_dir = str(script_dir / "data" / "lung3d")

    print("Starting LIDC-IDRI XML processing...")
    print(f"XML root directory: {xml_root_dir}")
    print(f"Output directory: {output_dir}")

    # Process all XML files
    records = process_all_xml_files(xml_root_dir, output_dir)

    # Print summary
    if records:
        print(f"\nProcessing complete!")
        print(f"Total patients processed: {len(set(r['patient_id'] for r in records))}")
        print(f"Total nodules found: {len(records)}")
        print(f"Output directory: {output_dir}")
        print(f"Dataset CSV: {Path(output_dir) / 'dataset.csv'}")
        print(f"Images directory: {Path(output_dir) / 'imagesTr'}")
        print(f"Labels directory: {Path(output_dir) / 'labelsTr'}")

        # Show sample of results
        print(f"\nSample results:")
        for i, record in enumerate(records[:3]):
            print(f"Patient {i+1}: {record['patient_id']}")
            print(f"  - Nodule ID: {record['nodule_id']}")
            print(f"  - Series UID: {record['series_uid'][:20]}...")
    else:
        print("No records processed successfully")


if __name__ == "__main__":
    main()
