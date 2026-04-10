import argparse
from pathlib import Path
import numpy as np
import nibabel as nib


def stats(arr: np.ndarray):
    arr = np.asarray(arr)
    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr))
    zero_pct = float(np.mean(arr == 0) * 100.0)
    return {
        "min": min_v,
        "max": max_v,
        "mean": mean_v,
        "std": std_v,
        "zero_pct": zero_pct,
    }


def verify_case(img_path: Path, lbl_path: Path):
    img = nib.load(str(img_path))
    lbl = nib.load(str(lbl_path))

    img_data = img.get_fdata()
    lbl_data = lbl.get_fdata()

    img_spacing = img.header.get_zooms()[:3]
    lbl_spacing = lbl.header.get_zooms()[:3]

    img_stats = stats(img_data)
    lbl_unique = np.unique(lbl_data)

    ok_shape = img_data.shape == lbl_data.shape
    ok_spacing = np.allclose(img_spacing, lbl_spacing, rtol=1e-5)

    return {
        "image": {
            "path": str(img_path),
            "shape": img_data.shape,
            "spacing": tuple(img_spacing),
            **img_stats,
        },
        "label": {
            "path": str(lbl_path),
            "shape": lbl_data.shape,
            "spacing": tuple(lbl_spacing),
            "unique": lbl_unique.tolist(),
        },
        "checks": {
            "shape_match": bool(ok_shape),
            "spacing_match": bool(ok_spacing),
            "nonzero_image": bool(
                img_stats["std"] > 0 and img_stats["zero_pct"] < 100.0
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Verify nnUNet preprocessed dataset")
    parser.add_argument(
        "--dir",
        type=str,
        required=True,
        help="Task directory, e.g. data/nnUNet_preprocessed/Task301_LungLIDC",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=3,
        help="Number of samples to check from each split (train/val)",
    )
    args = parser.parse_args()

    task_dir = Path(args.dir)

    # 获取训练集和验证集文件
    images_tr = sorted((task_dir / "imagesTr").glob("lidc_*.nii.gz"))
    labels_tr = sorted((task_dir / "labelsTr").glob("lidc_*.nii.gz"))
    images_val = sorted((task_dir / "imagesVal").glob("lidc_*.nii.gz"))
    labels_val = sorted((task_dir / "labelsVal").glob("lidc_*.nii.gz"))

    print(f"Task dir: {task_dir}")
    print(
        f"Training set - imagesTr: {len(images_tr)} files, labelsTr: {len(labels_tr)} files"
    )
    print(
        f"Validation set - imagesVal: {len(images_val)} files, labelsVal: {len(labels_val)} files"
    )

    total_files = len(images_tr) + len(images_val)
    print(f"Total files: {total_files}")

    if args.samples == -1:
        # 检查全部文件
        samples_tr = len(images_tr)
        samples_val = len(images_val)
        print(f"Checking ALL files: {samples_tr} training + {samples_val} validation")
    else:
        # 检查指定数量的样本
        samples_tr = min(args.samples, len(images_tr), len(labels_tr))
        samples_val = min(args.samples, len(images_val), len(labels_val))
        print(f"Checking {samples_tr} training + {samples_val} validation samples")

    issues = []
    total_checked = 0

    # 检查训练集
    if samples_tr > 0:
        print(f"\n=== Checking Training Set ===")
        for i in range(samples_tr):
            res = verify_case(images_tr[i], labels_tr[i])
            print("-" * 80)
            print(
                f"Training Case {i}:\n  Image: {Path(res['image']['path']).name}\n  Label: {Path(res['label']['path']).name}"
            )
            print(
                f"  Shape: {res['image']['shape']}, Spacing: {res['image']['spacing']}"
            )
            print(
                f"  Image stats: min={res['image']['min']:.3f}, max={res['image']['max']:.3f}, mean={res['image']['mean']:.3f}, std={res['image']['std']:.3f}, zero%={res['image']['zero_pct']:.2f}%"
            )
            print(
                f"  Label shape: {res['label']['shape']}, Spacing: {res['label']['spacing']}, Unique: {res['label']['unique']}"
            )
            print(
                f"  Checks: shape_match={res['checks']['shape_match']}, spacing_match={res['checks']['spacing_match']}, nonzero_image={res['checks']['nonzero_image']}"
            )

            if not all(res["checks"].values()):
                issues.append(("Training", images_tr[i], labels_tr[i], res["checks"]))
            total_checked += 1

    # 检查验证集
    if samples_val > 0:
        print(f"\n=== Checking Validation Set ===")
        for i in range(samples_val):
            res = verify_case(images_val[i], labels_val[i])
            print("-" * 80)
            print(
                f"Validation Case {i}:\n  Image: {Path(res['image']['path']).name}\n  Label: {Path(res['label']['path']).name}"
            )
            print(
                f"  Shape: {res['image']['shape']}, Spacing: {res['image']['spacing']}"
            )
            print(
                f"  Image stats: min={res['image']['min']:.3f}, max={res['image']['max']:.3f}, mean={res['image']['mean']:.3f}, std={res['image']['std']:.3f}, zero%={res['image']['zero_pct']:.2f}%"
            )
            print(
                f"  Label shape: {res['label']['shape']}, Spacing: {res['label']['spacing']}, Unique: {res['label']['unique']}"
            )
            print(
                f"  Checks: shape_match={res['checks']['shape_match']}, spacing_match={res['checks']['spacing_match']}, nonzero_image={res['checks']['nonzero_image']}"
            )

            if not all(res["checks"].values()):
                issues.append(
                    ("Validation", images_val[i], labels_val[i], res["checks"])
                )
            total_checked += 1

    print("-" * 80)
    print(f"Total checked: {total_checked} cases")
    if issues:
        print(f"Found {len(issues)} issue(s):")
        for split, img_p, lbl_p, checks in issues:
            print(f"  {split} - {img_p.name} / {lbl_p.name} => {checks}")
    else:
        print("All checked cases look good.")


if __name__ == "__main__":
    main()
