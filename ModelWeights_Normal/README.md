# Trained weights

`python Train.py --exp <name>` writes one folder here per model: `unet`, `attention_unet`, `classifier`.

| File | Content |
|---|---|
| `best.pt` | weights with the best validation score, used by `Evaluate.py` and `Inference.py` |
| `last.pt` | full training state, used by `--resume` |
| `log.csv` | loss and scores per epoch |
| `summary.json` | best score and settings |

Git ignores everything in this folder except this file.
