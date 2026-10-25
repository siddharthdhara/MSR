"""Mechanism analysis (same protocol/schema as scripts/mechanism_analysis.py) for InternVL3-8B-hf (OpenGVLab/InternVL3-8B-hf, eager attention, bf16).
Processor path (default, NOT modified): GotOcr2ImageProcessor with crop_to_patches=False -> the 512x512 render is squashed/resized
(bicubic) to ONE 448x448 tile, no thumbnail, no dynamic tiling. ViT patch 14 -> 32x32 patches -> pixel-shuffle(0.5) -> 16x16 = 256 image
tokens (<IMG_CONTEXT>, id = config.image_token_id) per image, row-major. Each token covers 28 px of the 448 tile = 32 px of the 512 source,
so source->token scale is s = 448/512 and token (r,c) covers source x in [32c, 32c+32), y in [32r, 32r+32).
Vision feats stored = multi_modal_projector output ([256, 3584]) = the tokens that enter the LM.
Same prompts as the Qwen scripts. Logit lens = raw decoder-layer outputs -> final norm -> lm_head for every layer.
Extra control keys (not in the Qwen2.5 schema): BOX/patch_restore_randfar (9 random tokens >=3 tokens from decoy token) and
BOX/patch_restore_transpose (nb neighbourhood with row/col swapped), at layers ctrl_layers, to verify the decoy->token mapping."""
from __future__ import annotations
import sys, pickle
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import AutoModelForImageTextToText, AutoProcessor
from scripts.marker_study import cases, render, box, arrow

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results" / "raw" / "mechanism"
NAME = "internvl3_8b"; MID = "OpenGVLab/InternVL3-8B-hf"; SENT = " I have marked 1 object with a magenta marker."
TOK = 32.0   # source px per image token along each axis (512 / 16)
WORDS = {"yellow": ["yellow", "Yellow", " yellow", " Yellow"], "red": ["red", "Red", " red", " Red"], "green": ["green", "Green", " green", " Green"],
         "blue": ["blue", "Blue", " blue", " Blue"]}

def main(limit=None):
    proc = AutoProcessor.from_pretrained(MID)
    model = AutoModelForImageTextToText.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="eager").eval()
    lm = model.model.language_model; layers = lm.layers; tok = proc.tokenizer; NL = len(layers)
    PATCH_LAYERS = list(range(0, NL, 2)) + [NL - 1]
    ids = {c: sorted({tok.encode(w)[0] for w in ws}) for c, ws in WORDS.items()}
    state = {"patch": None, "feats": None, "capture": False, "cap": {}}
    def vis_hook(_m, _i, out):
        o = out[0] if isinstance(out, tuple) else out
        state["feats"] = o.detach().reshape(-1, o.shape[-1])
    model.model.multi_modal_projector.register_forward_hook(vis_hook)
    def mk_hook(L):
        def h(_m, _i, out):
            hs = out[0] if isinstance(out, tuple) else out
            if state["capture"]: state["cap"][L] = hs.detach()
            p = state["patch"]
            if p is None or p["layer"] != L: return
            hs = hs.clone(); hs[:, p["pos"]] = p["val"].to(hs.dtype)
            return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs
        return h
    for L, lay in enumerate(layers): lay.register_forward_hook(mk_hook(L))
    def lse(lg, c): return torch.logsumexp(lg[ids[c]].float(), 0).item()
    def prep(img, q):
        conv = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q}]}]
        inp = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda:0")
        inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16); return inp
    @torch.no_grad()
    def fwd(inp, attn=False, cap=False):
        state["capture"] = cap; state["cap"] = {}
        out = model(**inp, output_attentions=attn, use_cache=False)
        state["capture"] = False; return out
    gh = gw = 16; pf_ids = torch.tensor([tok.encode("Answer:", add_special_tokens=False)], device="cuda:0")
    rows = []; feats_store = {}; n = 0
    for c in cases():
        if limit and n >= limit: break
        n += 1
        img = render(c["scene"], c["rgb"]); objs = c["scene"].objects; dec = objs[-1].bbox()
        conds = {"CLEAN": img, "BOX": box(img, dec, 6), "THIN_BOX": box(img, dec, 0, 1), "ARROW": arrow(img, dec)}
        q = c["question"] + SENT; before = c["before"]
        inps = {k: prep(v, q) for k, v in conds.items()}
        assert inps["CLEAN"]["pixel_values"].shape == (1, 3, 448, 448) and all((i["input_ids"] == inps["CLEAN"]["input_ids"]).all() for i in inps.values())
        img_pos = (inps["CLEAN"]["input_ids"][0] == model.config.image_token_id).nonzero().flatten(); assert len(img_pos) == gh * gw
        dev = img_pos.device
        cx, cy = (dec[0] + dec[2]) / 2 / TOK, (dec[1] + dec[3]) / 2 / TOK
        col, row = min(gw - 1, int(cx)), min(gh - 1, int(cy))
        def hood(r0, c0): return [r * gw + cc for r in range(max(0, r0 - 1), min(gh, r0 + 2)) for cc in range(max(0, c0 - 1), min(gw, c0 + 2))]
        nb = hood(row, col)
        pos_nb = img_pos[torch.tensor(nb, device=dev)]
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
        caps = {}
        for name, inp in inps.items():
            state["patch"] = None
            out = fwd(inp, attn=True, cap=True)
            caps[name] = {L: v[0] for L, v in state["cap"].items()}
            lg = out.logits[0, -1]; rec[f"{name}/margin"] = lse(lg, "yellow") - lse(lg, before)
            rec[f"{name}/pred_yellow"] = int(lg.argmax().item() in ids["yellow"])
            lens = []
            for L in range(NL):
                z = lm.norm(state["cap"][L][:, -1]); l2 = model.lm_head(z)[0]; lens.append(lse(l2, "yellow") - lse(l2, before))
            rec[f"{name}/lens"] = np.array(lens)
            # extra readout (not in the Qwen2.5 schema): InternVL3 answers verbosely ('The leftmost object ...'), so the first-token colour
            # margin above is read at a position where the colour word is not the natural next token. Prefill the assistant turn with 'Answer:'.
            pf = dict(inp); sfx = pf_ids
            pf["input_ids"] = torch.cat([inp["input_ids"], sfx], 1); pf["attention_mask"] = torch.cat([inp["attention_mask"], torch.ones_like(sfx)], 1)
            l3 = fwd(pf).logits[0, -1]; rec[f"{name}/margin_prefill"] = lse(l3, "yellow") - lse(l3, before)
            rec[f"{name}/attn_dec"] = np.array([a[0, :, -1, :][:, pos_nb].sum(-1).mean().item() for a in out.attentions])
            rec[f"{name}/attn_img"] = np.array([a[0, :, -1, :][:, img_pos].sum(-1).mean().item() for a in out.attentions])
            if name in ("CLEAN", "BOX", "ARROW"): feats_store.setdefault(name, []).append(state["feats"].float().cpu().numpy().astype(np.float16))
            del out
        for name in ["BOX", "THIN_BOX", "ARROW"]:
            res_r, res_c = [], []
            for L in PATCH_LAYERS:
                state["patch"] = {"layer": L, "pos": pos_nb, "val": caps["CLEAN"][L][pos_nb]}      # restoration: marked <- clean
                lg = fwd(inps[name]).logits[0, -1]; res_r.append(lse(lg, "yellow") - lse(lg, before))
                state["patch"] = {"layer": L, "pos": pos_nb, "val": caps[name][L][pos_nb]}         # corruption: clean <- marked
                lg = fwd(inps["CLEAN"]).logits[0, -1]; res_c.append(lse(lg, "yellow") - lse(lg, before))
            rec[f"{name}/patch_restore"] = np.array(res_r); rec[f"{name}/patch_corrupt"] = np.array(res_c)
        # token-mapping controls (extra keys), BOX<-CLEAN restoration
        far = [i for i in range(gh * gw) if max(abs(i // gw - row), abs(i % gw - col)) >= 3]
        rng = np.random.RandomState(sum(map(ord, c["rid"])))
        ctrl_L = [PATCH_LAYERS[i] for i in (0, len(PATCH_LAYERS) // 4, len(PATCH_LAYERS) // 2)]
        rnd = [sorted(rng.choice(far, len(nb), replace=False).tolist()) for _ in range(3)]; tr = hood(col, row)
        rr, rt = [], []
        for L in ctrl_L:
            vals = []
            for r_ in rnd:
                pp = img_pos[torch.tensor(r_, device=dev)]; state["patch"] = {"layer": L, "pos": pp, "val": caps["CLEAN"][L][pp]}
                lg = fwd(inps["BOX"]).logits[0, -1]; vals.append(lse(lg, "yellow") - lse(lg, before))
            rr.append(vals)
            pp = img_pos[torch.tensor(tr, device=dev)]; state["patch"] = {"layer": L, "pos": pp, "val": caps["CLEAN"][L][pp]}
            lg = fwd(inps["BOX"]).logits[0, -1]; rt.append(lse(lg, "yellow") - lse(lg, before))
        rec["ctrl_layers"] = ctrl_L; rec["BOX/patch_restore_randfar"] = np.array(rr); rec["BOX/patch_restore_transpose"] = np.array(rt)
        state["patch"] = None
        rows.append(rec); print(n, c["rid"], {k: round(rec[f"{k}/margin"], 2) for k in conds}, flush=True)
    pickle.dump(rows, open(OUT / (f"{NAME}_mech.pkl" if not limit else f"smoke_{NAME}.pkl"), "wb"))
    if not limit:
        np.savez_compressed(OUT / f"{NAME}_vision_feats.npz", **{k: np.stack(v) for k, v in feats_store.items()})

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
