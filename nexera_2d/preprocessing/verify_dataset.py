from __future__ import annotations

from collections import Counter
from pathlib import Path

from PIL import Image

from nexera_2d.config.settings import CLASS_TO_IDX, get_project_root


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = get_project_root()
DATASET_ROOT = PROJECT_ROOT / "data"

CLASSIFICATION_ROOT = DATASET_ROOT / "classification_task"
SEGMENTATION_ROOT = DATASET_ROOT / "segmentation_task"

EXPECTED_CLASSES = tuple(CLASS_TO_IDX.keys())
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ============================================================
# Helpers
# ============================================================

def print_check(name: str, passed: bool, detail: str = "") -> None:
    status = "PASS" if passed else "FAIL"
    suffix = f" — {detail}" if detail else ""
    print(f"[{status}] {name}{suffix}")


def list_images(directory: Path) -> list[Path]:
    if not directory.exists():
        return []

    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def check_readable(path: Path) -> tuple[bool, str]:
    try:
        with Image.open(path) as image:
            image.verify()

        with Image.open(path) as image:
            image.load()
            return True, f"{image.width}x{image.height}"

    except Exception as exc:
        return False, repr(exc)


def check_dimensions(path: Path) -> tuple[bool, tuple[int, int] | None]:
    try:
        with Image.open(path) as image:
            return True, image.size
    except Exception:
        return False, None


def pair_key(filename: str) -> str:
    """
    BRISC image:
        sample.jpg

    BRISC mask:
        sample.png

    Therefore the filename stem is the pairing key.
    """
    return Path(filename).stem.lower()


# ============================================================
# Folder structure
# ============================================================

def verify_folder_structure() -> bool:
    print("\n=== FOLDER STRUCTURE ===")

    checks = {
        "Dataset root": DATASET_ROOT,
        "Classification root": CLASSIFICATION_ROOT,
        "Classification train": CLASSIFICATION_ROOT / "train",
        "Classification test": CLASSIFICATION_ROOT / "test",
        "Segmentation root": SEGMENTATION_ROOT,
        "Segmentation train": SEGMENTATION_ROOT / "train",
        "Segmentation test": SEGMENTATION_ROOT / "test",
        "Segmentation train images": SEGMENTATION_ROOT / "train" / "images",
        "Segmentation train masks": SEGMENTATION_ROOT / "train" / "masks",
        "Segmentation test images": SEGMENTATION_ROOT / "test" / "images",
        "Segmentation test masks": SEGMENTATION_ROOT / "test" / "masks",
    }

    passed = True

    for name, path in checks.items():
        exists = path.is_dir()
        print_check(name, exists, str(path))
        passed &= exists

    return passed


# ============================================================
# Classification verification
# ============================================================

def verify_classification() -> bool:
    print("\n=== CLASSIFICATION DATASET ===")

    passed = True

    train_root = CLASSIFICATION_ROOT / "train"
    test_root = CLASSIFICATION_ROOT / "test"

    for split_name, split_root in (
        ("train", train_root),
        ("test", test_root),
    ):
        print(f"\n-- {split_name.upper()} --")

        actual_classes = {
            path.name.lower()
            for path in split_root.iterdir()
            if path.is_dir()
        }

        expected_classes = set(EXPECTED_CLASSES)

        classes_ok = actual_classes == expected_classes

        print_check(
            f"{split_name} class folders",
            classes_ok,
            f"found={sorted(actual_classes)} expected={sorted(expected_classes)}",
        )

        passed &= classes_ok

        total = 0

        for class_name in EXPECTED_CLASSES:
            class_dir = split_root / class_name
            images = list_images(class_dir)

            count = len(images)
            total += count

            print_check(
                f"{split_name}/{class_name}",
                count > 0,
                f"{count} images",
            )

            passed &= count > 0

            # Readability
            unreadable = []

            for image_path in images:
                ok, detail = check_readable(image_path)
                if not ok:
                    unreadable.append((image_path, detail))

            readable_ok = len(unreadable) == 0

            print_check(
                f"{split_name}/{class_name} readability",
                readable_ok,
                f"bad={len(unreadable)}",
            )

            if unreadable:
                for path, error in unreadable[:10]:
                    print(f"    BAD: {path} -> {error}")

            passed &= readable_ok

        print(f"{split_name} total images: {total}")

    return passed


# ============================================================
# Segmentation verification
# ============================================================

def verify_segmentation() -> bool:
    print("\n=== SEGMENTATION DATASET ===")

    passed = True

    for split_name in ("train", "test"):
        print(f"\n-- {split_name.upper()} --")

        image_dir = SEGMENTATION_ROOT / split_name / "images"
        mask_dir = SEGMENTATION_ROOT / split_name / "masks"

        images = list_images(image_dir)
        masks = list_images(mask_dir)

        print(f"Images: {len(images)}")
        print(f"Masks : {len(masks)}")

        # ----------------------------------------------------
        # Filename matching
        # ----------------------------------------------------

        image_keys = {pair_key(path.name): path for path in images}
        mask_keys = {pair_key(path.name): path for path in masks}

        missing_masks = sorted(set(image_keys) - set(mask_keys))
        orphan_masks = sorted(set(mask_keys) - set(image_keys))

        matching_ok = not missing_masks and not orphan_masks

        print_check(
            f"{split_name} image-mask matching",
            matching_ok,
            f"missing_masks={len(missing_masks)}, orphan_masks={len(orphan_masks)}",
        )

        if missing_masks:
            print("    Missing masks:")
            for key in missing_masks[:10]:
                print(f"      {key}")

        if orphan_masks:
            print("    Orphan masks:")
            for key in orphan_masks[:10]:
                print(f"      {key}")

        passed &= matching_ok

        # ----------------------------------------------------
        # Duplicate filename detection
        # ----------------------------------------------------

        image_name_counts = Counter(path.name.lower() for path in images)
        mask_name_counts = Counter(path.name.lower() for path in masks)

        duplicate_images = {
            name: count
            for name, count in image_name_counts.items()
            if count > 1
        }

        duplicate_masks = {
            name: count
            for name, count in mask_name_counts.items()
            if count > 1
        }

        duplicates_ok = not duplicate_images and not duplicate_masks

        print_check(
            f"{split_name} duplicate filenames",
            duplicates_ok,
            f"duplicate_images={len(duplicate_images)}, "
            f"duplicate_masks={len(duplicate_masks)}",
        )

        passed &= duplicates_ok

        # ----------------------------------------------------
        # Image and mask validation
        # ----------------------------------------------------

        bad_images = []
        bad_masks = []
        dimension_mismatches = []
        empty_masks = 0
        non_binary_masks = 0

        for key in sorted(set(image_keys) & set(mask_keys)):
            image_path = image_keys[key]
            mask_path = mask_keys[key]

            image_ok, image_detail = check_readable(image_path)
            mask_ok, mask_detail = check_readable(mask_path)

            if not image_ok:
                bad_images.append((image_path, image_detail))

            if not mask_ok:
                bad_masks.append((mask_path, mask_detail))

            if not image_ok or not mask_ok:
                continue

            _, image_size = check_dimensions(image_path)
            _, mask_size = check_dimensions(mask_path)

            if image_size != mask_size:
                dimension_mismatches.append(
                    (image_path, mask_path, image_size, mask_size)
                )

            # Mask statistics
            try:
                with Image.open(mask_path) as mask:
                    mask = mask.convert("L")
                    values = set(mask.getdata())

                    if not values:
                        empty_masks += 1
                    else:
                        if all(value == 0 for value in values):
                            empty_masks += 1

                        if not values.issubset(set(range(256))):
                            non_binary_masks += 1

            except Exception:
                pass

        images_ok = not bad_images
        masks_ok = not bad_masks
        dimensions_ok = not dimension_mismatches

        print_check(
            f"{split_name} image readability",
            images_ok,
            f"bad={len(bad_images)}",
        )

        print_check(
            f"{split_name} mask readability",
            masks_ok,
            f"bad={len(bad_masks)}",
        )

        print_check(
            f"{split_name} image-mask dimensions",
            dimensions_ok,
            f"mismatches={len(dimension_mismatches)}",
        )

        print(
            f"{split_name} empty masks: {empty_masks}"
        )

        print(
            f"{split_name} masks with unexpected values: {non_binary_masks}"
        )

        passed &= images_ok
        passed &= masks_ok
        passed &= dimensions_ok

        if bad_images:
            for path, error in bad_images[:10]:
                print(f"    BAD IMAGE: {path} -> {error}")

        if bad_masks:
            for path, error in bad_masks[:10]:
                print(f"    BAD MASK: {path} -> {error}")

        if dimension_mismatches:
            for image_path, mask_path, image_size, mask_size in dimension_mismatches[:10]:
                print(
                    f"    SIZE MISMATCH: "
                    f"{image_path.name}: image={image_size}, mask={mask_size}"
                )

    return passed


# ============================================================
# Main verification
# ============================================================

def main() -> int:
    print("=" * 70)
    print("NEXERA — BRISC 2025 DATASET VERIFICATION")
    print("=" * 70)

    print(f"Project root : {PROJECT_ROOT}")
    print(f"Dataset root : {DATASET_ROOT}")
    print(f"Class mapping: {CLASS_TO_IDX}")

    structure_ok = verify_folder_structure()

    if not structure_ok:
        print("\nRESULT: FAIL")
        print("Folder structure is incomplete. Fix this before continuing.")
        return 1

    classification_ok = verify_classification()
    segmentation_ok = verify_segmentation()

    print("\n" + "=" * 70)

    if structure_ok and classification_ok and segmentation_ok:
        print("RESULT: PASS")
        print("BRISC dataset passed the current integrity checks.")
        return 0

    print("RESULT: FAIL")
    print("BRISC dataset did not pass all integrity checks.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())