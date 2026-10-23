"""Gate F0/F1 pilot script (TASK_LIST.md sec.4).

Builds a tiny set of original/edited scene pairs (additive decoy insertion),
renders them, captures the real Qwen2.5-VL-3B-Instruct processor tensors for
each, and tests for:
  (a) exact collision at the T_pre/T_tokens stage (byte-identical pixel_values
      + identical image_grid_thw), and
  (b) near-collision diagnostics (L2/Linf/mean-abs/frac-nonzero) when not exact.

Also records a naive "downsample-only" control: resize both images to the
model's *minimum* processed grid and see if differences vanish there, as a
positive control that our pipeline can detect a real information-destroying
resize (sanity check that the test harness isn't trivially broken).

Writes results/raw/pilot_collisions.json with full provenance.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ads.scene_graph.generator import make_base_scene, insert_decoy, render, image_sha256
from ads.interfaces.qwen25vl import capture, exact_equal, near_distance, MODEL_ID

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "raw"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def tiny_decoy_grid():
    """Sweep decoy size (pixels, native 512x512 canvas) at a fixed location
    far from existing objects, per A04/A06-style small grid (coarse pilot
    scale, not the full sweep)."""
    sizes = [1, 2, 4, 8, 16, 32]
    positions = [(450, 450)]  # bottom-right empty region, away from the 3 base objects
    for size in sizes:
        for (cx, cy) in positions:
            yield size, cx, cy


def main():
    base = make_base_scene(seed=0)
    base_img = render(base)
    base_obs = capture(base_img)

    results = []
    for size, cx, cy in tiny_decoy_grid():
        edited = insert_decoy(
            base, shape="circle", color="yellow", cx=cx, cy=cy, size=size,
            new_scene_id=f"edit-size{size}-{cx}-{cy}",
        )
        edited_img = render(edited)
        edited_obs = capture(edited_img)

        exact = exact_equal(base_obs, edited_obs)
        dist = near_distance(base_obs, edited_obs)

        # Human/source visibility proxy (TASK_LIST F1): is the decoy region's
        # pixel-level footprint nonzero and does it differ from background at
        # native resolution? This is NOT a claim of human-subjects validation;
        # see go_no_go.md for the honest caveat.
        native_diff = sum(
            1 for px in edited_img.crop((cx - size, cy - size, cx + size, cy + size)).getdata()
            if px != (235, 235, 230)
        )

        results.append({
            "decoy_size_px": size,
            "decoy_pos": [cx, cy],
            "original_image_sha256": image_sha256(base_img),
            "edited_image_sha256": image_sha256(edited_img),
            "images_byte_identical": image_sha256(base_img) == image_sha256(edited_img),
            "processor_model_id": MODEL_ID,
            "base_grid_thw": base_obs.image_grid_thw,
            "edited_grid_thw": edited_obs.image_grid_thw,
            "base_pixel_values_sha256": base_obs.pixel_values_sha256,
            "edited_pixel_values_sha256": edited_obs.pixel_values_sha256,
            "exact_collision_at_Tpre_Ttokens": exact,
            "near_distance": dist,
            "native_visible_decoy_pixel_count": native_diff,
            "human_visibility_claim": "NOT VALIDATED (no human annotators run; pixel-count proxy only)",
        })
        print(f"decoy_size={size:3d}px pos={(cx,cy)} exact_collision={exact} "
              f"native_pixels={native_diff} dist={dist}")

    downsample_control = run_downsample_positive_control(base_img, insert_decoy(
        base, shape="circle", color="yellow", cx=450, cy=450, size=1, new_scene_id="edit-control"
    ))

    out = {
        "gate": "F0_F1_pilot",
        "model_id": MODEL_ID,
        "n_pairs": len(results),
        "results": results,
        "downsample_positive_control": downsample_control,
    }
    out_path = OUT_DIR / "pilot_collisions.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {out_path}")


def run_downsample_positive_control(base_img, edited_scene_img_scene):
    """Sanity check: if we resize both images down to a tiny fixed size with a
    naive PIL resize (NOT the real processor), do near-identical pixel-size
    decoys actually vanish? This validates the harness can detect a real
    information-destroying transform, as a contrast to the processor test."""
    from ads.scene_graph.generator import render
    edited_img = render(edited_scene_img_scene)
    small_a = base_img.resize((16, 16))
    small_b = edited_img.resize((16, 16))
    identical = list(small_a.getdata()) == list(small_b.getdata())
    return {"resize_to": [16, 16], "naive_pil_resize_images_identical": identical}


if __name__ == "__main__":
    main()
