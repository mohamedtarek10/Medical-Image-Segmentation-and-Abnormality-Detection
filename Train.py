"""Train segmentation or classification. Resumable, AMP, early stopping.
  python Train.py --exp unet            # start
  python Train.py --exp unet --resume   # continue from ModelWeights_Normal/<exp>/last.pt
"""
import argparse, csv, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from DataGenerator2D import CLASSES, DataGenerator2D
from Evaluation_matrices import SegLoss
from Models import Densenet, segmentation_model
from Utils import load_yaml, save_json, seed_all


def get_config(exp):
    base, e = load_yaml("configs/training.yaml"), load_yaml("configs/experiments.yaml")[exp]
    return {**base[e["task"]], **e, "seed": base["seed"], "workers": base["workers"], "exp": exp}


def make_net(c):
    if c["task"] == "segmentation": return segmentation_model(c["model"])
    return Densenet(len(c["targets"]), c["model"].get("pretrained", True)).build_model()


def loaders(c, data, limit=None):
    out = []
    for split in ("train", "val"):
        if c["task"] == "segmentation":
            df = pd.read_csv(data["seg_manifest"]); md, tg = data["masks_dir"], None
        else:
            df = pd.read_csv(data["manifest"]); md, tg = None, c["targets"]
        df = df[df.split == split]
        if limit: df = df.sample(min(limit, len(df)), random_state=c["seed"])
        ds = DataGenerator2D(df, data["cache_dir"], md, c["size"], tg, c["augment"] if split == "train" else None)
        tr = split == "train"
        out.append(DataLoader(ds, c["batch_size"], shuffle=tr, drop_last=tr, num_workers=c["workers"], pin_memory=True,
                              persistent_workers=c["workers"] > 0))
    return out


def hard_dice(p, t):
    s = p.sum((1, 2)) + t.sum((1, 2))
    return torch.where(s > 0, 2 * (p & t).sum((1, 2)) / s.clamp(min=1), torch.ones_like(s, dtype=torch.float32))


@torch.no_grad()
def validate(net, dl, c, lossf, dev):
    net.eval(); tot = n = 0; inter = None; ys, ps = [], []
    for b in dl:
        x = b["image"].to(dev, non_blocking=True)
        y = b["mask" if c["task"] == "segmentation" else "y"].to(dev, non_blocking=True)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"): o = net(x)
        tot += float(lossf(o.float(), y)) * len(x); n += len(x)
        if c["task"] == "segmentation":
            p = o.argmax(1)
            d = torch.stack([hard_dice(p == k, y == k) for k in range(1, o.shape[1])], 1)
            inter = d if inter is None else torch.cat([inter, d])
        else:
            ys.append(y.cpu()); ps.append(o.float().sigmoid().cpu())
    m = {"val_loss": tot / n}
    if c["task"] == "segmentation":
        for k, v in enumerate(inter.mean(0).tolist(), 1): m["dice_" + CLASSES[k].replace(" ", "_")] = v
        iou = inter / (2 - inter)
        m["iou"] = float(iou.mean()); m["score"] = float(inter.mean())
    else:
        from sklearn.metrics import roc_auc_score
        y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
        for k, t in enumerate(c["targets"]): m["auc_" + t] = roc_auc_score(y[:, k], p[:, k])
        m["score"] = float(np.mean([m["auc_" + t] for t in c["targets"]]))
    return m


def run(c, resume=False, limit=None, epochs=None, out=None, data=None):
    seed_all(c["seed"]); dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu": print("WARNING: CUDA unavailable, training on CPU")
    data = data or load_yaml("configs/dataset.yaml"); out = Path(out or f"ModelWeights_Normal/{c['exp']}"); out.mkdir(parents=True, exist_ok=True)
    tr, va = loaders(c, data, limit); net = make_net(c).to(dev); epochs = epochs or c["epochs"]
    lossf = SegLoss(**c["loss"]) if c["task"] == "segmentation" else torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "max", factor=0.5, patience=c["lr_patience"])
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda"); acc = c.get("accumulate", 1)
    start, best, bad, log = 0, -1.0, 0, []
    if resume:
        s = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); sch.load_state_dict(s["sch"]); scaler.load_state_dict(s["scaler"])
        start, best, bad, log = s["epoch"] + 1, s["best"], s["bad"], s["log"]
        print(f"resumed at epoch {start}, best {best:.4f}")
    for ep in range(start, epochs):
        if bad >= c["patience"]: break
        net.train(); t0 = time.time(); tot = n = 0
        if dev == "cuda": torch.cuda.reset_peak_memory_stats()
        for i, b in enumerate(tr):
            x = b["image"].to(dev, non_blocking=True)
            y = b["mask" if c["task"] == "segmentation" else "y"].to(dev, non_blocking=True)
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"): o = net(x)
            loss = lossf(o.float(), y)
            if not torch.isfinite(loss): raise RuntimeError(f"non-finite loss at epoch {ep} step {i}")
            scaler.scale(loss / acc).backward()
            if (i + 1) % acc == 0 or i + 1 == len(tr):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            tot += float(loss.detach()) * len(x); n += len(x)
        t_train = time.time() - t0
        m = validate(net, va, c, lossf, dev); sch.step(m["score"])
        row = {"epoch": ep, "train_loss": tot / n, **m, "lr": opt.param_groups[0]["lr"], "train_s": t_train, "epoch_s": time.time() - t0,
               "img_per_s": n / t_train, "gpu_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else 0}
        log.append(row); better = m["score"] > best + 1e-4
        best, bad = (m["score"], 0) if better else (best, bad + 1)
        if better: torch.save({"net": net.state_dict(), "cfg": c, "epoch": ep, "val": m}, out / "best.pt")
        state = {"net": net.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "scaler": scaler.state_dict(),
                 "epoch": ep, "best": best, "bad": bad, "log": log, "cfg": c}
        torch.save(state, out / "last.tmp"); (out / "last.tmp").replace(out / "last.pt")
        with open(out / "log.csv", "w", newline="") as f:
            w = csv.DictWriter(f, row.keys()); w.writeheader(); w.writerows(log)
        print(f"ep {ep:3d} loss {row['train_loss']:.4f} val {m['val_loss']:.4f} score {m['score']:.4f} best {best:.4f} "
              f"{row['img_per_s']:.1f} img/s {row['gpu_gb']:.2f} GB {row['epoch_s']:.0f}s", flush=True)
    save_json({"best_score": best, "epochs_run": len(log), "params": sum(p.numel() for p in net.parameters()), "config": c}, out / "summary.json")
    return log


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--exp", required=True); a.add_argument("--resume", action="store_true")
    a.add_argument("--limit", type=int); a.add_argument("--epochs", type=int); a.add_argument("--out"); a = a.parse_args()
    run(get_config(a.exp), a.resume, a.limit, a.epochs, a.out)
