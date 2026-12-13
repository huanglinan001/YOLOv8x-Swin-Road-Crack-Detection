"""生成亮度调整、加噪、颜色抖动和水平翻转样本，同步保存标注。"""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "examples"
IMAGES = ROOT / "images/train"
LABELS = ROOT / "labels/train"


def main():
    rng = np.random.default_rng(20261213)
    for stem, operation in [("00010", "bright"), ("00009", "noise"),
                            ("00012", "color"), ("00009", "flip")]:
        img = cv2.imdecode(np.fromfile(IMAGES / f"{stem}.jpg", np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(stem)
        label = (LABELS / f"{stem}.txt").read_text(encoding="utf-8")
        if operation == "bright":
            img = np.clip(img.astype(np.float32) * 1.15, 0, 255).astype(np.uint8)
        elif operation == "noise":
            img = np.clip(img + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)
        elif operation == "color":
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 0] = (hsv[..., 0] + 4) % 180
            hsv[..., 1] = np.minimum(hsv[..., 1] * 1.2, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        else:
            img = cv2.flip(img, 1)
            rows = []
            for line in label.splitlines():
                if line.strip():
                    c, x, y, w, h = line.split()
                    rows.append(f"{c} {1 - float(x):.12f} {y} {w} {h}")
            label = "\n".join(rows) + "\n"
        name = f"{stem}_{operation}"
        ok, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise IOError(name)
        encoded.tofile(IMAGES / f"{name}.jpg")
        (LABELS / f"{name}.txt").write_text(label, encoding="utf-8")
        print(name)


if __name__ == "__main__":
    main()
