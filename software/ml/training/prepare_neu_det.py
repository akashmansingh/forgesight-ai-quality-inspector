"""Extract NEU-DET zip and convert Pascal VOC XML annotations into YOLO format.

Splits NEU-DET/train -> train, and splits NEU-DET/validation evenly per class
into val and test so a held-out test split is available for evaluation.
"""
from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

NEU_CLASSES: Tuple[str, ...] = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
)

CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(NEU_CLASSES)}


def voc_box_to_yolo(
    xmin: float, ymin: float, xmax: float, ymax: float, img_w: float, img_h: float
) -> Tuple[float, float, float, float]:
    """Convert Pascal VOC (xmin, ymin, xmax, ymax) to normalized YOLO (xc, yc, w, h)."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Invalid image dimensions: {img_w}x{img_h}")
    x_c = max(0.0, min(1.0, ((xmin + xmax) / 2.0) / img_w))
    y_c = max(0.0, min(1.0, ((ymin + ymax) / 2.0) / img_h))
    w = max(0.0, min(1.0, (xmax - xmin) / img_w))
    h = max(0.0, min(1.0, (ymax - ymin) / img_h))
    return x_c, y_c, w, h


def parse_voc_xml(xml_path: Path, class_map: Dict[str, int] = CLASS_TO_ID) -> List[str]:
    """Parse one Pascal VOC XML file into YOLO label lines."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing <size> in {xml_path}")
    img_w = float(size.findtext("width", "0"))
    img_h = float(size.findtext("height", "0"))

    lines: List[str] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in class_map:
            raise ValueError(f"Unknown class '{name}' in {xml_path}")
        box = obj.find("bndbox")
        if box is None:
            continue
        xmin = float(box.findtext("xmin", "0"))
        ymin = float(box.findtext("ymin", "0"))
        xmax = float(box.findtext("xmax", "0"))
        ymax = float(box.findtext("ymax", "0"))
        xc, yc, w, h = voc_box_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h)
        lines.append(f"{class_map[name]} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    return lines


def _copy_sample(img_path: Path, xml_path: Path, out_root: Path, split: str) -> None:
    img_dir = out_root / "images" / split
    lbl_dir = out_root / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(img_path, img_dir / img_path.name)
    yolo_lines = parse_voc_xml(xml_path)
    (lbl_dir / f"{img_path.stem}.txt").write_text(
        "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
        encoding="utf-8",
    )


def prepare_neu_det(zip_path: Path, out_dir: Path) -> Dict[str, int]:
    """Extract NEU-DET zip and build YOLO train/val/test directories + dataset.yaml."""
    raw_dir = out_dir / "raw"
    yolo_dir = out_dir / "yolo"
    raw_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)

    neu_root = raw_dir / "NEU-DET"
    if not neu_root.is_dir():
        raise FileNotFoundError(f"Expected NEU-DET directory inside {zip_path}")

    counts = {"train": 0, "val": 0, "test": 0}

    # 1. Train split
    train_img_dir = neu_root / "train" / "images"
    train_ann_dir = neu_root / "train" / "annotations"
    for img_path in sorted(train_img_dir.rglob("*.jpg")):
        xml_path = train_ann_dir / f"{img_path.stem}.xml"
        if xml_path.is_file():
            _copy_sample(img_path, xml_path, yolo_dir, "train")
            counts["train"] += 1

    # 2. Split validation deterministically 50/50 per class prefix into val and test
    val_img_dir = neu_root / "validation" / "images"
    val_ann_dir = neu_root / "validation" / "annotations"
    by_prefix: Dict[str, List[Path]] = defaultdict(list)
    for img_path in sorted(val_img_dir.rglob("*.jpg")):
        prefix = img_path.stem.rsplit("_", 1)[0]
        by_prefix[prefix].append(img_path)

    for prefix, paths in sorted(by_prefix.items()):
        for idx, img_path in enumerate(paths):
            xml_path = val_ann_dir / f"{img_path.stem}.xml"
            if not xml_path.is_file():
                continue
            target_split = "val" if idx % 2 == 0 else "test"
            _copy_sample(img_path, xml_path, yolo_dir, target_split)
            counts[target_split] += 1

    yaml_lines = [
        f"path: {yolo_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(NEU_CLASSES)}",
        "names:",
        *[f"  {idx}: {name}" for idx, name in enumerate(NEU_CLASSES)],
    ]
    (yolo_dir / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare NEU-DET zip for YOLO training")
    parser.add_argument(
        "--zip",
        type=Path,
        default=Path(r"C:\Work\Resources\Datasets\NEU Surface Defect Database.zip"),
        help="Path to NEU Surface Defect Database.zip",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/datasets/neu-det"),
        help="Output directory under data/ (gitignored)",
    )
    args = parser.parse_args()
    counts = prepare_neu_det(args.zip, args.out)
    print(f"Prepared NEU-DET YOLO dataset at {args.out / 'yolo'}: {counts}")
    print(f"Dataset YAML: {(args.out / 'yolo' / 'dataset.yaml').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
