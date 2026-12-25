"""Fetch only what the project needs. Re-running resumes.
  python 'DATA ORGANIZER/download_data.py' metadata|manifest|images|masks
`images` reads selected members out of the remote zips with HTTP range requests, and checks each CRC.
"""
import argparse, io, sys, threading, time, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests, yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Annotations import load_boxes, load_metadata, select_subset


class HttpFile(io.RawIOBase):
    """Seekable read-only file over HTTP ranges."""
    def __init__(self, url, session):
        self.url, self.s, self.pos = url, session, 0
        self.real, self.t = None, 0
        self._resolve()

    def _resolve(self):
        r = self.s.get(self.url, headers={"Range": "bytes=0-0"}, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["Content-Range"].split("/")[1])
        self.real, self.t = r.url, time.time()

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, o, w=0):
        self.pos = o if w == 0 else self.pos + o if w == 1 else self.size + o
        return self.pos

    def readinto(self, buf):
        data = self.fetch(len(buf)); buf[:len(data)] = data
        return len(data)

    def fetch(self, n):
        n = min(n, self.size - self.pos)
        if n <= 0: return b""
        for k in range(6):
            try:
                if time.time() - self.t > 1500: self._resolve()
                r = self.s.get(self.real, headers={"Range": f"bytes={self.pos}-{self.pos+n-1}"}, timeout=60)
                if r.status_code == 206 and len(r.content) == n:
                    self.pos += n
                    return r.content
                self._resolve()
            except requests.RequestException:
                pass
            time.sleep(2 ** k)
        raise IOError(f"range read failed: {self.url}")


def member(url_file, info, session):
    """One request covering local header + data; zipfile then verifies the CRC."""
    f = HttpFile.__new__(HttpFile)
    f.__dict__.update(url=url_file.url, s=session, pos=info.header_offset, real=url_file.real, t=url_file.t, size=url_file.size)
    blob = f.fetch(info.compress_size + 30 + len(info.filename.encode()) + 1024)
    n, e = int.from_bytes(blob[26:28], "little"), int.from_bytes(blob[28:30], "little")
    raw = blob[30 + n + e: 30 + n + e + info.compress_size]
    data = raw if info.compress_type == 0 else zlib.decompress(raw, -15)
    if zlib.crc32(data) != info.CRC: raise IOError("CRC mismatch " + info.filename)
    return data


def images(cfg, workers):
    import pandas as pd
    out = Path(cfg["images_dir"]); out.mkdir(parents=True, exist_ok=True)
    want = [i for i in pd.read_csv(cfg["manifest"]).image if not (out / i).exists()]
    print("to fetch", len(want), flush=True)
    want = set(want); done = [0]; failed = []; lock = threading.Lock(); t0 = time.time()
    local = threading.local()
    for z in range(1, 13):
        if not want: break
        hf = HttpFile(f"{cfg['hf_base']}/images/images_{z:03d}.zip", requests.Session())
        infos = {Path(i.filename).name: i for i in zipfile.ZipFile(io.BufferedReader(hf, 1 << 20)).infolist()}
        todo = sorted(want & infos.keys())

        def one(name):
            if not hasattr(local, "s"): local.s = requests.Session()
            try:
                data = member(hf, infos[name], local.s)
                tmp = out / (name + ".part"); tmp.write_bytes(data); tmp.replace(out / name)
            except Exception as ex:
                with lock: failed.append((name, repr(ex)))
            with lock: done[0] += 1
        with ThreadPoolExecutor(workers) as ex: list(ex.map(one, todo))
        want -= set(todo)
        print(f"zip {z}: {len(todo)} files, total {done[0]}, failed {len(failed)}, {time.time()-t0:.0f}s", flush=True)
    print("not found in any zip:", len(want), "failed:", failed[:5])
    if want or failed: sys.exit(1)


def verify(path, sha):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while c := f.read(1 << 22): h.update(c)
    if h.hexdigest() != sha:
        Path(path).rename(str(path) + ".BAD"); sys.exit("SHA-256 mismatch, file rejected")
    print("sha256 ok", path)


def stream(url, dst):
    dst = Path(dst); dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    if dst.exists(): return print("exists", dst)
    for k in range(50):
        have = part.stat().st_size if part.exists() else 0
        try:
            with requests.get(url, headers={"Range": f"bytes={have}-"}, stream=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers["Content-Range"].split("/")[1]) if r.status_code == 206 else int(r.headers["Content-Length"])
                with open(part, "ab" if r.status_code == 206 else "wb") as f:
                    for c in r.iter_content(1 << 20): f.write(c)
            if part.stat().st_size == total:
                part.replace(dst); return print("ok", dst, total)
        except requests.RequestException as e:
            print("retry", repr(e)[:100], flush=True)
        time.sleep(3)
    sys.exit("download did not finish; run again to resume")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("what", choices=["metadata", "manifest", "images", "masks"])
    a.add_argument("--workers", type=int, default=12); a = a.parse_args()
    cfg = yaml.safe_load(open("configs/dataset.yaml"))
    if a.what == "metadata":
        for f in ("BBox_List_2017.csv", "Data_Entry_2017_v2020.csv", "test_list.txt", "train_val_list.txt"):
            stream(f"{cfg['hf_base']}/{f}", Path(cfg["annotations_dir"]) / f)
    elif a.what == "manifest":
        m = select_subset(load_metadata(cfg["annotations_dir"]), load_boxes(cfg["annotations_dir"]), cfg)
        m.to_csv(cfg["manifest"], index=False)
        print(m.groupby("split").agg(images=("image", "size"), patients=("patient", "nunique"), cardiomegaly=("Cardiomegaly", "sum"),
                                     effusion=("Effusion", "sum"), PA=("view", lambda v: round((v == "PA").mean(), 3))))
    elif a.what == "images": images(cfg, a.workers)
    else: 
        stream(cfg["chexmask_mirror"], cfg["chexmask_csv"]); verify(cfg["chexmask_csv"], cfg["chexmask_sha256"])
