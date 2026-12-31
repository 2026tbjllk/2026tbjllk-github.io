"""
下载训练素材（运行 python fetch_data.py）：
1. ESC-50 真实笑声 / 婴儿哭声（80 段，hf-mirror）
2. GTZAN 真实音乐片段（按 HTTP Range 从压缩包前 500MB 流式提取，均衡采样各流派）
"""
import collections
import concurrent.futures
import csv
import os
import subprocess
import tarfile
import time
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
ESC_DIR = os.path.join(BASE, "_esc50")
ESC_AUDIO = os.path.join(ESC_DIR, "audio")
MUSIC_DIR = os.path.join(BASE, "_music")
MUSIC_OUT = os.path.join(MUSIC_DIR, "gtzan")
UA = {"User-Agent": "Mozilla/5.0 (compatible; MLP-Sound-Lab/1.0; educational)"}
for d in (ESC_AUDIO, MUSIC_OUT):
    os.makedirs(d, exist_ok=True)


def fetch_bytes(url, timeout=40):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_esc50():
    csv_path = os.path.join(ESC_DIR, "esc50.csv")
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) < 100000:
        data = fetch_bytes("https://hf-mirror.com/datasets/TigreGotico/ESC-50/resolve/main/meta/esc50.csv")
        open(csv_path, "wb").write(data)
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    sel = [r for r in rows if r["category"] in ("laughing", "crying_baby")]

    def one(r):
        p = os.path.join(ESC_AUDIO, r["filename"])
        if os.path.exists(p) and os.path.getsize(p) > 10000:
            return True
        url = "https://hf-mirror.com/datasets/TigreGotico/ESC-50/resolve/main/" + r["filename"] + "?download=true"
        for _ in range(3):
            try:
                data = fetch_bytes(url, 35)
                if len(data) > 10000:
                    open(p, "wb").write(data)
                    return True
            except Exception:
                time.sleep(1)
        return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(one, sel))
    print("ESC-50 笑声/哭声:", sum(res), "/", len(sel))


def download_gtzan():
    existing = [f for f in os.listdir(MUSIC_OUT) if f.lower().endswith(".wav")]
    if len(existing) >= 120:
        print("GTZAN 音乐已就位:", len(existing), "段")
        return
    tar_path = os.path.join(MUSIC_DIR, "gtzan_head.tar.gz")
    url = "https://hf-mirror.com/datasets/Feanix/gtzan-5-sec/resolve/main/data/genres.tar.gz"
    if not os.path.exists(tar_path) or os.path.getsize(tar_path) < 500 * 1024 * 1024:
        subprocess.run(
            ["curl", "-sL", "--max-time", "600", "-r", "0-524288000", "-o", tar_path, url],
            check=True,
        )
    cnt = collections.Counter()
    try:
        with tarfile.open(tar_path, "r|gz") as t:
            for m in t:
                if not m.isfile():
                    continue
                base = os.path.basename(m.name)
                genre = base.split(".")[0]
                if not base.lower().endswith(".wav") or cnt[genre] >= 40:
                    continue
                f = t.extractfile(m)
                if not f:
                    continue
                data = f.read()
                if len(data) < 50000:
                    continue
                open(os.path.join(MUSIC_OUT, base), "wb").write(data)
                cnt[genre] += 1
    except Exception as e:
        print("  gzip 流结束（正常，分段截断）:", str(e)[:50])
    print("GTZAN 音乐提取:", sum(cnt.values()), "段", dict(sorted(cnt.items())))


if __name__ == "__main__":
    download_esc50()
    download_gtzan()
