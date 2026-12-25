# Trained weights

`python Train.py` writes the folder `unet`; `python Train.py --attention` writes `unet_attention`.

| File | Content |
|---|---|
| `best.pt` | weights with the best validation score, used by `Evaluate.py` and `Inference.py` |
| `last.pt` | full training state, used by `--resume` |
| `log.csv` | loss and scores per epoch |
| `summary.json` | best score and settings |

Git ignores everything in this folder except this file.
