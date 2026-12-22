"""把 data.json + 音频 内联进模板，生成自包含的 index.html（GitHub Pages 可直接托管）。"""
import json
import os
import base64

BASE = os.path.dirname(__file__)
tpl = open(os.path.join(BASE, "index.template.html"), encoding="utf-8").read()
data = json.load(open(os.path.join(BASE, "assets", "data.json"), encoding="utf-8"))

# 音频转 base64 data URI，内嵌进页面，实现完全自包含（离线可试听）
audio_map = {}
for v, fname in data["demos"].items():
    path = os.path.join(BASE, "assets", "audio", fname)
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    audio_map[v] = f"data:audio/wav;base64,{b64}"
data["audio_data"] = audio_map

compact = json.dumps(data, separators=(",", ":"))
html = tpl.replace("/*__DATA__*/", compact)
out = os.path.join(BASE, "index.html")
open(out, "w", encoding="utf-8").write(html)
print("built", out, len(html), "chars")
