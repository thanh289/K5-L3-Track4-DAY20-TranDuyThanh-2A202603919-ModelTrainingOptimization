"""Đo một run trên val. Chỉ chạy test sau khi đã chốt model và ngưỡng.

    python tools/evaluate.py runs/base_s0 --data data/coco8/data.yaml --preview
    python tools/evaluate.py runs/wsd_s0 --data data/coco8/data.yaml --split test --final

Mặc định đo val. Val lưu đường cong confidence để chọn ngưỡng bằng tools/calibrate.py.
Trên test, precision và recall dùng ngưỡng đã khóa. mAP dùng toàn bộ thứ hạng dự đoán.
--reuse kiểm checkpoint, nội dung ảnh và nhãn của tập đo, cùng thiết lập trước khi dùng số đã lưu.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from common import RUNS, default_device, env_info, file_digest, load_yaml, read_json, split_digest, write_json


def metrics_dict(m, threshold: float | None = None) -> dict:
    seg = getattr(m, "seg", None)
    b = seg if seg is not None else m.box
    # Ultralytics reports a row per class with ground truth, even if recall is zero.
    pc_rows, rc_rows = np.asarray(b.p_curve), np.asarray(b.r_curve)
    conf = np.asarray(getattr(b, "px", []))
    if len(pc_rows):
        pc, rc = pc_rows.mean(0), rc_rows.mean(0)
        if len(conf) != len(pc):
            conf = np.linspace(0, 1, len(pc))
    else:
        conf = np.linspace(0, 1, 1000)
        pc = rc = np.zeros_like(conf)
    f1 = 2 * pc * rc / (pc + rc + 1e-16)
    precision = float(np.interp(threshold, conf, pc)) if threshold is not None else float(b.mp)
    recall = float(np.interp(threshold, conf, rc)) if threshold is not None else float(b.mr)
    points = np.unique(np.r_[np.arange(0, len(conf), 10), len(conf) - 1])
    out = {"map50_95": float(b.map), "map50": float(b.map50), "precision": precision, "recall": recall,
           "n_classes_seen": len(pc_rows),
           "curves": {"conf": conf[points].round(4).tolist(),
                      "precision": pc[points].round(4).tolist(), "recall": rc[points].round(4).tolist(),
                      "f1": f1[points].round(4).tolist()}}
    if seg is not None:
        out["task"] = "segment"
        out["mask_map50_95"] = float(seg.map)
        out["mask_map50"] = float(seg.map50)
        if getattr(m, "box", None) is not None:
            out["box_map50_95"] = float(m.box.map)
            out["box_map50"] = float(m.box.map50)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="runs/<name> (uses weights/best.pt), a .pt file, or an exported model (dir/file)")
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. int8 -> eval_val_int8.json")
    ap.add_argument("--data", required=True, help="data.yaml with train/val/test splits")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threshold", type=float, help="confidence threshold already chosen on val")
    ap.add_argument("--reuse", action="store_true", help="reuse saved results only when the evaluation inputs match")
    ap.add_argument("--preview", action="store_true", help="write prediction and label images from val")
    a = ap.parse_args()
    if a.preview and a.split != "val":
        ap.error("--preview chỉ dùng cho val.")
    if a.split == "test" and not a.final:
        raise SystemExit("test is for the final model only: add --final (it will be logged in runs/TEST_LOG.txt)")

    from ultralytics import YOLO

    run = Path(a.run)
    if (run / "weights" / "best.pt").exists():
        w, out_dir = run / "weights" / "best.pt", run
    elif run.exists():
        w = run  # a .pt or an exported model (onnx file, openvino dir, ...)
        out_dir = run.parent.parent if run.parent.name == "weights" else run.parent
    else:
        raise SystemExit(f"not found: {run}")
    data = Path(a.data).resolve()
    if not data.is_file():
        raise SystemExit(f"Không tìm thấy {data}.")
    cfg = load_yaml(data)
    if not cfg or not cfg.get(a.split):
        raise SystemExit(f"{data} chưa khai báo tập {a.split}.")

    threshold = a.threshold
    threshold_path = out_dir / "threshold.json"
    if a.split == "test":
        if threshold_path.is_file():
            saved = read_json(threshold_path)
            chosen = saved.get("chosen", {}).get("conf")
            if chosen is None:
                raise SystemExit(f"Không thấy ngưỡng val trong {threshold_path}.")
            chosen = float(chosen)
            if threshold is not None and threshold != chosen:
                ap.error("--threshold khác ngưỡng đã chốt trên val trong threshold.json.")
            threshold = chosen
        elif threshold is None:
            raise SystemExit("Chọn ngưỡng trên val bằng calibrate.py trước, hoặc truyền --threshold đã chốt.")
    if threshold is not None and not 0.001 <= threshold <= 1:
        raise SystemExit("--threshold phải từ 0.001 đến 1.")

    output = out_dir / f"eval_{a.split}{'_' + a.tag if a.tag else ''}.json"
    device = a.device or default_device()
    inputs = {
        "weights_sha256": file_digest(w) if w.is_file() else None,
        "data_split_sha256": split_digest(data, a.split),
        "threshold": threshold,
        "imgsz_override": a.imgsz,
        "device": str(device),
        "preview": a.preview,
    }
    preview_dir = RUNS / "_val" / f"{out_dir.name}_val"
    if output.is_file() and (a.reuse or a.split == "test"):
        saved = read_json(output) if a.reuse else {}
        preview_exists = not a.preview or any(preview_dir.glob("val_batch*_pred.jpg"))
        if (a.reuse and inputs["weights_sha256"] and saved.get("run") == out_dir.name
                and saved.get("split") == a.split and saved.get("inputs") == inputs and preview_exists):
            print(f"Dùng lại số đo đã lưu ở {output}.")
            return
        if a.split == "test":
            ap.error(f"đã có {output}. Giữ kết quả test và kiểm tra checkpoint, dữ liệu và ngưỡng đã chốt.")
        ap.error(f"{output} có thiết lập khác hoặc thiếu ảnh xem trước. "
                 "Để đo lại val, chạy lệnh riêng và bỏ --reuse.")

    model = YOLO(str(w))
    ckpt = getattr(model, "ckpt", None) or {}
    if not isinstance(ckpt, dict):
        ckpt = {}
    imgsz = a.imgsz or int((ckpt.get("train_args") or {}).get("imgsz", 640))
    res = {"run": out_dir.name, "weights": str(w), "split": a.split, "imgsz": imgsz,
           "env": env_info(), "inputs": inputs}
    if threshold is not None:
        res["threshold"] = threshold
        print(f"P/R tại ngưỡng đã khóa {threshold:.4f}. mAP đo trên toàn bộ thứ hạng dự đoán.")

    if a.split == "test":
        RUNS.mkdir(parents=True, exist_ok=True)
        with (RUNS / "TEST_LOG.txt").open("a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{out_dir.name}\tthreshold={threshold}\n")

    # Keep the prediction floor low for AP. Read P/R from the curve at the fixed point.
    metrics = model.val(data=str(data), split=a.split, imgsz=imgsz, device=device,
                        conf=0.001, plots=a.preview, verbose=False,
                        project=str(RUNS / "_val"), name=f"{out_dir.name}_{a.split}", exist_ok=True)
    res.update(metrics_dict(metrics, threshold))
    if a.split == "test":
        del res["curves"]
    if res.get("task") == "segment":
        print(f"{a.split}: Mask mAP50-95 {res['map50_95']:.3f}  Mask mAP50 {res['map50']:.3f}  "
              f"P {res['precision']:.3f}  R {res['recall']:.3f}  (Box mAP50 {res.get('box_map50', 0.0):.3f})")
    else:
        print(f"{a.split}: mAP50-95 {res['map50_95']:.3f}  mAP50 {res['map50']:.3f}  "
              f"P {res['precision']:.3f}  R {res['recall']:.3f}")
    write_json(res, output)
    if a.preview:
        print(f"Ảnh dự đoán và nhãn trên val: {preview_dir}")
    if a.split == "test":
        n = len((RUNS / "TEST_LOG.txt").read_text(encoding="utf-8").splitlines())
        if n > 1:
            print(f"NOTE: test has now been evaluated {n} times (runs/TEST_LOG.txt). Report that number honestly.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
