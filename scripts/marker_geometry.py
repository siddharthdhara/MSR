"""Per (case, condition) marker geometry: Chebyshev distance d_min from the nearest drawn marker pixel to the decoy's bounding box
(0 = marker pixel inside/adjacent), and whether any marker pixel falls in the decoy's 28x28 merged-token cell under Qwen2.5-VL's 504-px resize
(token grid: ceil position * 504/512 / 28). Output: results/aggregated/marker_geometry.json {row_case#cond: {dmin, cooccupy}}."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.marker_study import cases, render, build_conditions
ROOT = Path(__file__).resolve().parents[1]

def main():
    dets = json.loads((ROOT / "results/raw/marker_study/sam3_dets.json").read_text()); out = {}
    for c in cases():
        img = render(c["scene"], c["rgb"]); base = np.array(img); dec = c["scene"].objects[-1]; x1, y1, x2, y2 = dec.bbox()
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2; s = 504 / 512; cell = (int(cx * s // 28), int(cy * s // 28))
        for name, (im, _, _) in build_conditions(c, img, dets.get(c["rid"])).items():
            a = np.array(im); mask = (a == np.array([255, 0, 255])).all(-1) & ~(base == np.array([255, 0, 255])).all(-1)
            if not mask.any(): out[f"{c['rid']}#{name}"] = {"dmin": None, "cooccupy": False, "n_px": 0}; continue
            ys, xs = np.nonzero(mask); dx = np.maximum(np.maximum(x1 - xs, xs - x2), 0); dy = np.maximum(np.maximum(y1 - ys, ys - y2), 0); d = np.maximum(dx, dy)
            co = bool(((xs * s // 28).astype(int) == cell[0]).__and__((ys * s // 28).astype(int) == cell[1]).any())
            out[f"{c['rid']}#{name}"] = {"dmin": int(d.min()), "cooccupy": co, "n_px": int(mask.sum())}
    (ROOT / "results/aggregated/marker_geometry.json").write_text(json.dumps(out)); print(len(out))

if __name__ == "__main__": main()
