"""Make a clean dataset with separate train / val / test splits.

    python tools/prepare_data.py --source coco8                 # 1-minute smoke test (4 train / 4 val)
    python tools/prepare_data.py --source construction-ppe      # fallback dataset (CC BY 4.0), re-split 60/20/20
    python tools/prepare_data.py --source coco128               # 128 COCO images re-split (see the warning below)
    python tools/prepare_data.py --source path/to/day18/data.yaml --keep-splits   # your N18 dataset as it is
    python tools/prepare_data.py --source path/to/images_and_labels --group "^(.+?)_\\d+"   # split by source

Why: Ultralytics' coco128.yaml uses the SAME 128 images for train and val, so its val score measures
memory, not generalisation. And coco8/coco128 come from COCO train2017, which the pretrained yolo26*.pt
weights were trained on: with COCO weights, even a clean re-split of coco128 is "seen before". Use coco8
only as a smoke test; measure on your own N18 data or on construction-ppe. This script never lets one image (or one group, e.g. one video) sit in two splits.
Output: data/<name>/{images,labels}/{train,val,test} + data/<name>/data.yaml (absolute path).
"""
from __future__ import annotations

import argparse
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from common import LAB, images_in, label_for, load_yaml, save_yaml, split_dir


def gather_from_yaml(src: Path) -> tuple[dict[str, list[Path]], dict]:
    d = load_yaml(src)
    out = {}
    for s in ("train", "val", "test"):
        p = split_dir(src, s)
        if p is not None:
            if not p.is_dir():
                raise ValueError(f"không thấy thư mục ảnh {s}: {p}")
            out[s] = images_in(p)
    return out, d.get("names")


BUILTIN = ("coco8", "coco128", "construction-ppe", "crack-seg", "african-wildlife", "kitti", "signature", "medical-pills")


def resolve_builtin(name: str) -> Path:
    """Download an Ultralytics sample dataset and return a yaml pointing at it."""
    from ultralytics.data.utils import check_det_dataset
    info = check_det_dataset(f"{name}.yaml")
    root = Path(info["path"])
    y = root / f"_{name}_src.yaml"
    cfg = {"path": str(root), "train": str(info["train"]), "val": str(info["val"]), "names": info["names"]}
    if info.get("test"):
        cfg["test"] = str(info["test"])
    save_yaml(cfg, y)
    return y


def copy_image(src: Path, dst: Path, max_side: int) -> None:
    """Copy, downscaling the long side to max_side. YOLO labels are normalised, so they stay valid."""
    if max_side <= 0:
        shutil.copy2(src, dst)
        return
    from PIL import Image, ImageOps
    with Image.open(src) as original:
        if max(original.size) <= max_side:
            shutil.copy2(src, dst)
            return
        image = ImageOps.exif_transpose(original)
        image.thumbnail((max_side, max_side))
        image.convert("RGB").save(dst, quality=92)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="coco8 | coco128 | data.yaml | folder with images/, labels/ and classes.txt")
    ap.add_argument("--name", help="output name under data/ (default: from source)")
    ap.add_argument("--split", nargs=3, type=float, default=[0.6, 0.2, 0.2], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--group", help="regex on the file stem; group(1) = source id (video, session). Keeps groups whole")
    ap.add_argument("--keep-splits", action="store_true", help="keep the source's own train/val/test (e.g. N18 data)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-side", type=int, default=960, help="downscale long side when copying (0 = keep)")
    a = ap.parse_args()

    src = a.source
    name = a.name or ("mydata" if Path(src).stem == "data" else Path(src).stem) or "mydata"
    if not re.fullmatch(r"[\w-]+", name):
        ap.error("--name chỉ dùng chữ, số, dấu gạch ngang hoặc gạch dưới")
    if any(value < 0 for value in a.split) or sum(a.split) <= 0:
        ap.error("--split cần tỷ lệ không âm và tổng lớn hơn 0")
    pattern = None
    if a.group:
        try:
            pattern = re.compile(a.group, re.IGNORECASE)
        except re.error as exc:
            ap.error(f"--group không hợp lệ: {exc}")
        if pattern.groups < 1:
            ap.error("--group cần nhóm đầu tiên trong ngoặc chứa mã nguồn hoặc video")

    def group_key(image: Path) -> str:
        match = pattern.match(image.stem) if pattern else None
        return (match.group(1) or image.stem).casefold() if match else image.stem.casefold()

    names = None
    if src in BUILTIN:
        y = resolve_builtin(src)
        splits, names = gather_from_yaml(y)
        name = a.name or src
        if src == "coco8":
            a.keep_splits = True  # 4 train / 4 val, disjoint already; there is no test
            print("coco8: smoke test only (8 images, and they are part of the COCO data the weights saw)")
        elif src == "coco128":
            splits = {"all": splits["train"]}  # train == val in the original yaml
            print("coco128: its yaml uses the SAME images for train and val -> re-splitting into train/val/test")
            print("WARNING: coco128 is part of COCO train2017; COCO-pretrained weights have seen every image")
        elif not a.keep_splits:
            splits = {"all": sorted({p for v in splits.values() for p in v})}
    elif Path(src).suffix in (".yaml", ".yml"):
        splits, names = gather_from_yaml(Path(src))
        if not a.keep_splits:
            splits = {"all": sorted({p for v in splits.values() for p in v})}
    else:
        root = Path(src)
        splits = {"all": images_in(root / "images" if (root / "images").exists() else root)}
        cls = root / "classes.txt"
        if not cls.is_file() or not (names := cls.read_text(encoding="utf-8-sig").split()):
            raise SystemExit(f"{root}: cần classes.txt có tên lớp theo thứ tự class ID, bắt đầu từ 0.")

    if not a.keep_splits:
        imgs = splits["all"]
        if not imgs:
            ap.error("không tìm thấy ảnh nguồn")
        groups = defaultdict(list)
        for p in imgs:
            groups[group_key(p)].append(p)
        keys = sorted(groups)
        random.Random(a.seed).shuffle(keys)
        n = len(keys)
        n_tr = round(n * a.split[0] / sum(a.split))
        n_va = round(n * a.split[1] / sum(a.split))
        part = {"train": keys[:n_tr], "val": keys[n_tr:n_tr + n_va], "test": keys[n_tr + n_va:]}
        splits = {s: [p for k in ks for p in groups[k]] for s, ks in part.items()}
        print(f"{n} groups ({len(imgs)} images) -> " + ", ".join(f"{s} {len(v)}" for s, v in splits.items()))

    if not splits.get("train") or not splits.get("val"):
        ap.error("train và val phải có ảnh. Kiểm tra data.yaml hoặc tỷ lệ chia.")
    seen = {}
    source_splits = {}
    for split, images in splits.items():
        for image in images:
            if pattern:
                group = group_key(image)
                previous = source_splits.setdefault(group, split)
                if previous != split:
                    ap.error(f"nhóm nguồn {group!r} có ảnh ở cả {previous} và {split}. "
                             "Hãy sửa split gốc hoặc chia lại theo nhóm.")
            key = image.stem.casefold()
            if key in seen:
                old_split, old_image = seen[key]
                ap.error(f"tên ảnh bị trùng giữa {old_split}/{old_image.name} và {split}/{image.name}")
            seen[key] = (split, image)

    out = LAB / "data" / name
    if out.exists() or out.is_symlink():
        ap.error(f"đã có {out}. Giữ dữ liệu hiện có và chọn --name khác.")
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = {"path": str(out), "train": "images/train", "val": "images/val"}
    if splits.get("test"):
        cfg["test"] = "images/test"
    cfg["names"] = dict(enumerate(names)) if isinstance(names, list) else names or {}
    with TemporaryDirectory(prefix="prepare-", dir=out.parent) as temp:
        staged = Path(temp) / "dataset"
        for split, images in splits.items():
            for image in images:
                dst = staged / "images" / split / image.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                copy_image(image, dst, a.max_side)
                label = label_for(image)
                label_dst = staged / "labels" / split / (image.stem + ".txt")
                label_dst.parent.mkdir(parents=True, exist_ok=True)
                if label is not None and label.exists():
                    shutil.copy2(label, label_dst)
                else:
                    label_dst.write_text("", encoding="utf-8")
        save_yaml(cfg, staged / "data.yaml")
        if out.exists() or out.is_symlink():
            ap.error(f"đã có {out}. Chọn --name khác.")
        staged.rename(out)
    print("prepared: " + ", ".join(f"{split} {len(images)} ảnh" for split, images in splits.items()))
    if not cfg.get("test"):
        print("Chưa có test. Chuẩn bị một tập test độc lập trước bước đánh giá cuối.")
    print(f"wrote {out / 'data.yaml'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
