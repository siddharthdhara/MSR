"""Flexible renderer for the ablation matrix (A03-A07, A15, A18, A22, A23). Same geometry/colours as generator.render but with
controllable decoy alpha-blend, supersampled anti-aliasing, sub-pixel-grid shifts, extra decoys and textured backgrounds."""
from __future__ import annotations
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from ads.scene_graph.generator import COLOR_RGB, BACKGROUND_RGB, Scene, SceneObject

def _draw(d, o, rgb, k):
    bb = [v * k for v in o.bbox()]
    if o.shape == "circle": d.ellipse(bb, fill=rgb)
    elif o.shape == "square": d.rectangle(bb, fill=rgb)
    else: d.polygon([(o.cx * k, bb[1]), (bb[2], bb[3]), (bb[0], bb[3])], fill=rgb)

def texture_bg(w, h, seed, sigma=9.0):
    rng = np.random.default_rng(seed)
    low = np.array(Image.fromarray(rng.normal(0, 1, (h // 32, w // 32)).astype(np.float32)).resize((w, h), Image.BICUBIC))
    hi = rng.normal(0, 1, (h, w)).astype(np.float32)
    base = np.array(BACKGROUND_RGB, dtype=np.float32)[None, None, :]
    return np.clip(base + sigma * (low[..., None] * 1.2 + hi[..., None] * 0.6), 0, 255).astype(np.uint8)

def render_v(scene: Scene, decoy_rgb, n_decoys_in_scene=1, alpha=1.0, aa=1, texture_seed=None, extra: list[tuple[SceneObject, tuple]] = ()):
    """scene.objects[:-n_decoys_in_scene] are base objects; the remainder are decoys (first decoy gets decoy_rgb, others from `extra`)."""
    k = aa; w, h = scene.width, scene.height
    bg = Image.fromarray(texture_bg(w, h, texture_seed)) if texture_seed is not None else Image.new("RGB", (w, h), BACKGROUND_RGB)
    img = bg.resize((w * k, h * k), Image.NEAREST) if k > 1 else bg.copy(); d = ImageDraw.Draw(img)
    objs = sorted(scene.objects, key=lambda o: o.z_order); dec = scene.objects[-1] if scene.edit_op is not None else None   # clean (unedited) scenes have no decoy to recolour
    bgc = np.array(BACKGROUND_RGB, float)
    for o in objs:
        if o is dec:
            rgb = tuple(int(round(bgc[i] * (1 - alpha) + decoy_rgb[i] * alpha)) for i in range(3))
        else: rgb = COLOR_RGB[o.color]
        _draw(d, o, rgb, k)
    for o, rgb in extra: _draw(d, o, rgb, k)
    return img.resize((w, h), Image.LANCZOS) if k > 1 else img
