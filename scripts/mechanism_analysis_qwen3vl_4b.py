"""Mechanism analysis (same protocol/schema as scripts/mechanism_analysis.py) for Qwen3-VL-4B-Instruct (eager attention, bf16).
Differences vs the Qwen2.5-VL-3B script, all deliberate:
  * Qwen3-VL: patch_size 16, merge 2 -> a 512x512 image gives a 32x32 patch grid = 16x16 = 256 image tokens of 32x32 source px each
    (no resize: 512 is a multiple of 32, so scale s=1). Image token id = config.image_token_id (151655), row-major order.
  * DeepStack: visual features from 3 ViT layers are ADDED to the LM residual stream after decoder layers 0,1,2 at image positions.
    Residual states are therefore captured/patched AFTER the deepstack add (state 'after layer L' includes it), and for patching at
    L<2 the source run's deepstack embeds are substituted at the patched positions for the later deepstack additions.
  * vision feats stored = merger output (pooler_output, [256, 2560]); deepstack features are not stored.
  * Logit lens uses raw decoder-layer outputs + final norm + lm_head for every layer (the Qwen2.5 script applied norm twice at the last layer).
  * Margin = lse(yellow variants) - lse(stale colour variants), identical to the Qwen2.5 script."""
from __future__ import annotations
import sys, pickle
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import AutoModelForImageTextToText, AutoProcessor
from scripts.marker_study import cases, render, box, arrow

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results" / "raw" / "mechanism"
NAME = "qwen3vl_4b"; MID = "Qwen/Qwen3-VL-4B-Instruct"; SENT = " I have marked 1 object with a magenta marker."
import os; VERIFY = bool(os.environ.get("VERIFY"))
TOK = 32.0   # source px per image token (512 px image, s = 1)
WORDS = {"yellow": ["yellow", "Yellow", " yellow", " Yellow"], "red": ["red", "Red", " red", " Red"], "green": ["green", "Green", " green", " Green"],
         "blue": ["blue", "Blue", " blue", " Blue"]}

def main(limit=None, only=None):
    proc = AutoProcessor.from_pretrained(MID)
    model = AutoModelForImageTextToText.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="eager").eval()
    lm = model.model.language_model; layers = lm.layers; tok = proc.tokenizer; NL = len(layers)
    PATCH_LAYERS = list(range(0, NL, 2)) + [NL - 1]
    ids = {c: sorted({tok.encode(w)[0] for w in ws}) for c, ws in WORDS.items()}
    state = {"patch": None, "feats": None, "ds": None, "capture": False, "cap": {}, "i": 0}
    def vis_hook(_m, _i, out):
        state["feats"] = out.pooler_output.detach(); state["ds"] = [d.detach() for d in out.deepstack_features]
    model.model.visual.register_forward_hook(vis_hook)
    def mk_hook(L):
        def h(_m, _i, out):
            hs = out[0] if isinstance(out, tuple) else out
            if state["capture"]: state["cap"][L] = hs.detach()
            p = state["patch"]
            if p is None or p["layer"] != L or L < 3: return      # L<3 patched inside the deepstack wrapper (after the add)
            hs = hs.clone(); hs[:, p["pos"]] = p["val"].to(hs.dtype)
            return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs
        return h
    for L, lay in enumerate(layers): lay.register_forward_hook(mk_hook(L))
    orig_ds = lm._deepstack_process
    def ds_wrap(hs, mask, emb):
        i = state["i"]; state["i"] += 1; p = state["patch"]
        if p is not None and i > p["layer"]:
            emb = emb.clone(); emb[p["nb"]] = p["ds"][i][p["nb"]].to(emb.dtype)
        out = orig_ds(hs, mask, emb)
        if p is not None and i == p["layer"]:
            out = out.clone(); out[:, p["pos"]] = p["val"].to(out.dtype)
        if state["capture"]: state["cap"][i] = out.detach()
        return out
    lm._deepstack_process = ds_wrap
    def lse(lg, c): return torch.logsumexp(lg[ids[c]].float(), 0).item()
    def prep(img, q):
        conv = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q}]}]
        inp = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda:0")
        inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16); return inp
    @torch.no_grad()
    def fwd(inp, attn=False, cap=False):
        state["i"] = 0; state["capture"] = cap; state["cap"] = {}
        out = model(**inp, output_attentions=attn, use_cache=False)
        state["capture"] = False; return out
    rows = []; feats_store = {}; n = 0
    for c in cases():
        if only is not None and c["rid"] not in only: continue
        if limit and n >= limit: break
        n += 1
        img = render(c["scene"], c["rgb"]); objs = c["scene"].objects; dec = objs[-1].bbox()
        conds = {"CLEAN": img, "BOX": box(img, dec, 6), "THIN_BOX": box(img, dec, 0, 1), "ARROW": arrow(img, dec)}
        q = c["question"] + SENT; before = c["before"]
        inps = {k: prep(v, q) for k, v in conds.items()}
        gthw = inps["CLEAN"]["image_grid_thw"][0].tolist(); gh, gw = gthw[1] // 2, gthw[2] // 2
        assert gh * gw == 256 and all((inp["input_ids"] == inps["CLEAN"]["input_ids"]).all() for inp in inps.values())
        img_pos = (inps["CLEAN"]["input_ids"][0] == model.config.image_token_id).nonzero().flatten(); assert len(img_pos) == gh * gw
        cx, cy = (dec[0] + dec[2]) / 2 / TOK, (dec[1] + dec[3]) / 2 / TOK
        col, row = min(gw - 1, int(cx)), min(gh - 1, int(cy))
        nb = [r * gw + cc for r in range(max(0, row - 1), min(gh, row + 2)) for cc in range(max(0, col - 1), min(gw, col + 2))]
        pos_nb = img_pos[torch.tensor(nb, device=img_pos.device)]; nb_t = torch.tensor(nb, device=img_pos.device)
        lab = np.zeros(gh * gw, dtype=np.int8)
        for oi, o in enumerate(objs):
            bb = o.bbox()
            for r in range(gh):
                for cc in range(gw):
                    x, y = (cc + .5) * TOK, (r + .5) * TOK
                    if bb[0] <= x <= bb[2] and bb[1] <= y <= bb[3]: lab[r * gw + cc] = oi + 1
        lab[row * gw + col] = len(objs)
        rec = {"case": c["rid"], "layout": c["layout"], "color": c["cname"], "size": c["size"], "margin": c["margin"], "pred": c["pred"], "before": before,
               "nb_tokens": nb, "tok_label": lab, "patch_layers": PATCH_LAYERS}
        caps, dss = {}, {}
        for name, inp in inps.items():
            state["patch"] = None
            out = fwd(inp, attn=True, cap=True)
            caps[name] = {L: v[0] for L, v in state["cap"].items()}; dss[name] = state["ds"]
            lg = out.logits[0, -1]; rec[f"{name}/margin"] = lse(lg, "yellow") - lse(lg, before)
            rec[f"{name}/pred_yellow"] = int(lg.argmax().item() in ids["yellow"])
            lens = []
            for L in range(NL):
                z = lm.norm(state["cap"][L][:, -1]); l2 = model.lm_head(z)[0]; lens.append(lse(l2, "yellow") - lse(l2, before))
            rec[f"{name}/lens"] = np.array(lens)
            rec[f"{name}/attn_dec"] = np.array([a[0, :, -1, :][:, pos_nb].sum(-1).mean().item() for a in out.attentions])
            rec[f"{name}/attn_img"] = np.array([a[0, :, -1, :][:, img_pos].sum(-1).mean().item() for a in out.attentions])
            if name in ("CLEAN", "BOX", "ARROW"): feats_store.setdefault(name, []).append(state["feats"].float().cpu().numpy().astype(np.float16))
            del out
        if VERIFY and n == 1:   # exactness check of the patching machinery: patching ALL positions must reproduce the source run
            allpos = torch.arange(inps["CLEAN"]["input_ids"].shape[1], device="cuda:0"); allnb = torch.arange(gh * gw, device="cuda:0")
            for L in [0, 1, 2, 3, 10, NL - 1]:
                state["patch"] = {"layer": L, "pos": allpos, "nb": allnb, "val": caps["CLEAN"][L][allpos], "ds": dss["CLEAN"]}
                lg = fwd(inps["BOX"]).logits[0, -1]
                print(f"VERIFY L={L}: BOX<-CLEAN(all pos) margin {lse(lg, 'yellow') - lse(lg, before):.3f} vs CLEAN {rec['CLEAN/margin']:.3f} (BOX {rec['BOX/margin']:.3f})", flush=True)
            state["patch"] = None
        for name in ["BOX", "THIN_BOX", "ARROW"]:
            res_r, res_c = [], []
            for L in PATCH_LAYERS:
                state["patch"] = {"layer": L, "pos": pos_nb, "nb": nb_t, "val": caps["CLEAN"][L][pos_nb], "ds": dss["CLEAN"]}   # restoration: marked <- clean
                lg = fwd(inps[name]).logits[0, -1]; res_r.append(lse(lg, "yellow") - lse(lg, before))
                state["patch"] = {"layer": L, "pos": pos_nb, "nb": nb_t, "val": caps[name][L][pos_nb], "ds": dss[name]}          # corruption: clean <- marked
                lg = fwd(inps["CLEAN"]).logits[0, -1]; res_c.append(lse(lg, "yellow") - lse(lg, before))
            rec[f"{name}/patch_restore"] = np.array(res_r); rec[f"{name}/patch_corrupt"] = np.array(res_c)
        # token-mapping control (extra keys): restore BOX<-CLEAN at 9 RANDOM image tokens >=3 tokens (Chebyshev) from the decoy token
        far = [i for i in range(gh * gw) if max(abs(i // gw - row), abs(i % gw - col)) >= 3]
        rng = np.random.RandomState(abs(hash(c["rid"])) % 2**31 if False else sum(map(ord, c["rid"])))
        ctrl_L = [PATCH_LAYERS[i] for i in (0, len(PATCH_LAYERS) // 4, len(PATCH_LAYERS) // 2)]; rr = []
        rnd = [sorted(rng.choice(far, len(nb), replace=False).tolist()) for _ in range(3)]
        for L in ctrl_L:
            vals = []
            for r_ in rnd:
                pp = img_pos[torch.tensor(r_, device=img_pos.device)]
                state["patch"] = {"layer": L, "pos": pp, "nb": torch.tensor(r_, device=img_pos.device), "val": caps["CLEAN"][L][pp], "ds": dss["CLEAN"]}
                lg = fwd(inps["BOX"]).logits[0, -1]; vals.append(lse(lg, "yellow") - lse(lg, before))
            rr.append(vals)
        rec["ctrl_layers"] = ctrl_L; rec["BOX/patch_restore_randfar"] = np.array(rr)     # [len(ctrl_L), 3 random draws]
        state["patch"] = None
        rows.append(rec); print(n, c["rid"], {k: round(rec[f"{k}/margin"], 2) for k in conds}, flush=True)
    if only is not None: return rows
    pickle.dump(rows, open(OUT / (f"{NAME}_mech.pkl" if not limit else f"smoke_{NAME}.pkl"), "wb"))
    if not limit:
        np.savez_compressed(OUT / f"{NAME}_vision_feats.npz", **{k: np.stack(v) for k, v in feats_store.items()})

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
