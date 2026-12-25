"""Train the U-Net that segments lungs and heart. Resumable, AMP, early stopping.
  python Train.py                # plain U-Net, saved in ModelWeights_Normal/unet
  python Train.py --attention    # with attention gates, saved in ModelWeights_Normal/unet_attention
  python Train.py --resume       # continue an interrupted run (add --attention for that version)
"""
import argparse, csv, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from DataGenerator2D import CLASSES, DataGenerator2D
from Evaluation_matrices import SegLoss
from Models import Unet
from Utils import load_yaml, save_json, seed_all


def get_config(attention=False):
    """Settings from configs/training.yaml. The name decides the folder in ModelWeights_Normal/."""
    c = load_yaml("configs/training.yaml"); c["model"] = {**c["model"], "attention": attention}
    return {**c, "exp": "unet_attention" if attention else "unet"}


def loaders(c, data, limit=None):
    out = []
    for split in ("train", "val"):
        df = pd.read_csv(data["manifest"]); df = df[df.split == split]
        if limit: df = df.sample(min(limit, len(df)), random_state=c["seed"])
        tr = split == "train"
        ds = DataGenerator2D(df, data["cache_dir"], data["masks_dir"], c["size"], c["augment"] if tr else None)
        out.append(DataLoader(ds, c["batch_size"], shuffle=tr, drop_last=tr, num_workers=c["workers"], pin_memory=True,
                              persistent_workers=c["workers"] > 0))
    return out


def hard_dice(p, t):
    s = p.sum((1, 2)) + t.sum((1, 2))
    return torch.where(s > 0, 2 * (p & t).sum((1, 2)) / s.clamp(min=1), torch.ones_like(s, dtype=torch.float32))


@torch.no_grad()
def batch_dice(o, y):
    """Dice of every image (rows) and organ (columns) from the network output."""
    p = o.argmax(1); return torch.stack([hard_dice(p == k, y == k) for k in range(1, o.shape[1])], 1)


def organ_scores(dice, prefix=""):
    """Mean Dice per organ, mean IoU, and score = mean Dice over the organs."""
    d = torch.cat(dice); m = {f"{prefix}dice_" + CLASSES[k].replace(" ", "_"): v for k, v in enumerate(d.mean(0).tolist(), 1)}
    return {**m, prefix + "iou": float((d / (2 - d)).mean()), prefix + "score": float(d.mean())}


@torch.no_grad()
def validate(net, dl, lossf, dev):
    net.eval(); tot = n = 0; dice = []
    for b in dl:
        x, y = b["image"].to(dev, non_blocking=True), b["mask"].to(dev, non_blocking=True)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"): o = net(x)
        tot += float(lossf(o.float(), y)) * len(x); n += len(x); dice.append(batch_dice(o, y))
    return {"val_loss": tot / n, **organ_scores(dice)}


def run(c, resume=False, limit=None, epochs=None, out=None, data=None, monitor=None):
    """monitor: optional object with step(epoch, batch, batches, loss), epoch(log) and finish(), such as Visualization.LiveTraining."""
    seed_all(c["seed"]); dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu": print("WARNING: CUDA unavailable, training on CPU")
    data = data or load_yaml("configs/dataset.yaml"); out = Path(out or f"ModelWeights_Normal/{c['exp']}"); out.mkdir(parents=True, exist_ok=True)
    tr, va = loaders(c, data, limit); net = Unet(**c["model"]).build_model().to(dev); epochs = epochs or c["epochs"]
    lossf = SegLoss(**c["loss"])
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "max", factor=0.5, patience=c["lr_patience"])
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda"); acc = c.get("accumulate", 1)
    start, best, bad, log = 0, -1.0, 0, []
    if resume:
        s = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); sch.load_state_dict(s["sch"]); scaler.load_state_dict(s["scaler"])
        start, best, bad, log = s["epoch"] + 1, s["best"], s["bad"], s["log"]
        print(f"resumed at epoch {start}, best {best:.4f}")
        if monitor and log: monitor.epoch(log)
    try:
        for ep in range(start, epochs):
            if bad >= c["patience"]: break
            net.train(); t0 = time.time(); tot = n = 0; dice = []
            if dev == "cuda": torch.cuda.reset_peak_memory_stats()
            for i, b in enumerate(tr):
                x, y = b["image"].to(dev, non_blocking=True), b["mask"].to(dev, non_blocking=True)
                with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"): o = net(x)
                loss = lossf(o.float(), y)
                if not torch.isfinite(loss): raise RuntimeError(f"non-finite loss at epoch {ep} step {i}")
                scaler.scale(loss / acc).backward()
                if (i + 1) % acc == 0 or i + 1 == len(tr):
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                tot += float(loss.detach()) * len(x); n += len(x); dice.append(batch_dice(o.detach(), y))
                if monitor: monitor.step(ep, i + 1, len(tr), tot / n)
            t_train = time.time() - t0
            m = validate(net, va, lossf, dev); sch.step(m["score"])
            row = {"epoch": ep, "train_loss": tot / n, **organ_scores(dice, "train_"), **m, "lr": opt.param_groups[0]["lr"], "train_s": t_train, "epoch_s": time.time() - t0,
                   "img_per_s": n / t_train, "gpu_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else 0}
            log.append(row); better = m["score"] > best + 1e-4
            best, bad = (m["score"], 0) if better else (best, bad + 1)
            if better: torch.save({"net": net.state_dict(), "cfg": c, "epoch": ep, "val": m}, out / "best.pt")
            state = {"net": net.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "scaler": scaler.state_dict(),
                     "epoch": ep, "best": best, "bad": bad, "log": log, "cfg": c}
            torch.save(state, out / "last.tmp"); (out / "last.tmp").replace(out / "last.pt")
            with open(out / "log.csv", "w", newline="") as f:
                w = csv.DictWriter(f, row.keys()); w.writeheader(); w.writerows(log)
            print(f"ep {ep + 1:3d} loss train {row['train_loss']:.4f} val {m['val_loss']:.4f} | Dice train {row['train_score']:.4f} val {m['score']:.4f} best {best:.4f} | "
                  f"{row['img_per_s']:.1f} img/s {row['gpu_gb']:.2f} GB {row['epoch_s']:.0f}s", flush=True)
            if monitor: monitor.epoch(log)
    finally:                                      # also when paused with the stop button
        if monitor: monitor.finish()
    save_json({"best_score": best, "epochs_run": len(log), "params": sum(p.numel() for p in net.parameters()), "config": c}, out / "summary.json")
    return log


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--attention", action="store_true", help="turn the attention gates on"); a.add_argument("--resume", action="store_true")
    a.add_argument("--limit", type=int); a.add_argument("--epochs", type=int); a.add_argument("--out"); a = a.parse_args()
    run(get_config(a.attention), a.resume, a.limit, a.epochs, a.out)
