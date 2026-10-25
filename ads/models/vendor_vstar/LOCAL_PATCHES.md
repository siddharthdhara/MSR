# Local changes to vendored V* (penghao-wu/vstar, MIT)
Source: github.com/penghao-wu/vstar (assets/ and test data excluded). Changes made for this project are listed below.

No source file inside vendor_vstar was modified. Added around it: ads/models/vstar_runner.py (single-image wrapper copying app.py's
inference() flow, plus an optional force_targets variant) and scripts/vstar_baseline.py. Runs only in .venv_vstar (Python 3.10,
torch 2.7.0+cu128, transformers 4.31.0, tokenizers 0.13.3, numpy 1.26.4, spacy 3.7.5 with cymem 2.0.8 / preshed 3.0.9 / murmurhash 1.0.10
pinned to fix a spacy tokenizer overflow). Excluded: assets/ images.
