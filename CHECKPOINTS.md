# Model checkpoints

The code and research artifacts are hosted on GitHub. The two large checkpoint
files are excluded from Git history and use the Hugging Face model repository
[siddharthdhara17/msr](https://huggingface.co/siddharthdhara17/msr) for distribution.
Both checkpoints have been uploaded and verified against the manifest.
The repository is private; authenticate with an account that has access.
The download helper defaults to verified Hugging Face commit
`ef7a71a9fab6c432d2d67e179846527f766e781c`.

From the project root:

```bash
python3 -m pip install huggingface_hub
python3 scripts/download_checkpoints.py
```

Authenticate locally with `hf auth login` or set
`HF_TOKEN` in your environment. Never commit tokens or credential files.

The script restores these paths and verifies their sizes and SHA-256 checksums
against `checkpoints/manifest.json`:

| Path | Size (bytes) | Model |
| --- | ---: | --- |
| `checkpoints/sam_hq_vit_h.pth` | 2,570,940,653 | SAM-HQ ViT-H |
| `yolov8x.pt` | 136,890,692 | YOLOv8x |

To select an immutable Hugging Face commit, use
`python3 scripts/download_checkpoints.py --revision <commit>`.

These are third-party pretrained weights, not models trained by this project.
Their upstream model licenses and terms continue to apply. See
[SAM-HQ](https://github.com/SysCV/sam-hq) and
[Ultralytics](https://github.com/ultralytics/ultralytics).

The publication copy was created by removing only these two checkpoint paths
from every Git commit. The original local repository, full history, and local
checkpoint files are preserved at
`/data/sid/submission-2/AdversarialDecisionSufficiency`. Use the sibling
`MSR-github` directory for subsequent GitHub commits and pushes.
