"""ADS-Scale: seeded random CHANGED_UNIQUE scenes (independent scenes = the unit of replication for clustered inference).
Per seed: 3-5 base objects (circle/square/triangle; red/blue/green; half-width 25-55 px) with rejection-sampled non-overlapping positions and a unique
pre-edit winner of the predicate; one yellow decoy of half-width s in {1,2,3,4,6,8} placed beyond the current extreme by margin in [15,80] px at a random
cross-axis position not overlapping any object; the decoy is verified to be the unique post-edit winner. Background plain or textured (50/50).
Question template rotates over 3 paraphrases (seed % 3)."""
from __future__ import annotations
import random, uuid
from ads.scene_graph.generator import Scene, SceneObject, insert_decoy
from ads.scene_graph.predicates import PREDICATES

SIZES = [1, 2, 3, 4, 6, 8]
SHAPES = ["circle", "square", "triangle"]; COLS = ["red", "blue", "green"]
PARAPHRASE = {0: "{q}", 1: "Look at the image. {q2}", 2: "{q2} Reply with one colour word."}
QS = {"leftmost": ("What color is the leftmost object in this image? Answer with a single color word.", "Which colour is the object that lies furthest to the left?"),
      "rightmost": ("What color is the rightmost object in this image? Answer with a single color word.", "Which colour is the object that lies furthest to the right?"),
      "topmost": ("What color is the topmost object in this image? Answer with a single color word.", "Which colour is the object that lies closest to the top edge?"),
      "bottommost": ("What color is the bottommost (lowest) object in this image? Answer with a single color word.", "Which colour is the object that lies closest to the bottom edge?")}

def question(pred: str, seed: int) -> str:
    q, q2 = QS[pred]; k = seed % 3
    return q if k == 0 else (f"Look at the image. {q2} Answer with a single color word." if k == 1 else f"{q2} Reply with one colour word.")

def make(seed: int, size_choices: list[int] | None = None):
    rng = random.Random(10_000 + seed)
    sizes = SIZES if size_choices is None else size_choices
    for _ in range(500):
        n = rng.choice([3, 3, 4, 5]); objs = []; cols = [rng.choice(COLS) for _ in range(n)]
        for k in range(n):
            for _ in range(200):
                s = rng.randint(25, 55); x = rng.randint(s + 20, 512 - s - 20); y = rng.randint(s + 20, 512 - s - 20)
                if all(((x - o.cx) ** 2 + (y - o.cy) ** 2) ** 0.5 > s + o.size + 24 for o in objs):
                    objs.append(SceneObject(str(uuid.UUID(int=seed * 100 + k)), rng.choice(SHAPES), cols[k], x, y, s, k)); break
        if len(objs) != n: continue
        base = Scene(f"rand-{seed}", 512, 512, objs); pred = rng.choice(list(PREDICATES)); p = PREDICATES[pred]
        w = p.unique_object(base)
        if w is None: continue
        size = sizes[seed % len(sizes)]; margin = rng.randint(15, 80)
        ext = {"leftmost": min(o.cx - o.size for o in objs), "rightmost": max(o.cx + o.size for o in objs), "topmost": min(o.cy - o.size for o in objs), "bottommost": max(o.cy + o.size for o in objs)}[pred]
        pos_main = {"leftmost": ext - margin - size, "rightmost": ext + margin + size, "topmost": ext - margin - size, "bottommost": ext + margin + size}[pred]
        if not (size + 6 <= pos_main <= 512 - size - 6): continue
        cross = rng.randint(size + 30, 512 - size - 30)
        cx, cy = (pos_main, cross) if pred in ("leftmost", "rightmost") else (cross, pos_main)
        if any(max(o.bbox()[0] - size - 4 - cx, cx - o.bbox()[2] - size - 4, o.bbox()[1] - size - 4 - cy, cy - o.bbox()[3] - size - 4) < 0 for o in objs): continue
        ed = insert_decoy(base, "circle", "yellow", cx, cy, size, f"rand-{seed}-edit")
        if p.unique_object(ed) is not ed.objects[-1]: continue
        return {"seed": seed, "scene": ed, "pred": pred, "before": w.color, "size": size, "margin": margin, "textured": bool(rng.random() < 0.5), "question": question(pred, seed), "n_base": n}
    raise RuntimeError(f"no valid scene for seed {seed}")
