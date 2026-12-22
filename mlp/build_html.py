"""把 assets/data.json 内联进模板，生成自包含的 index.html（GitHub Pages 可直接托管）。"""
import json
import os

BASE = os.path.dirname(__file__)
tpl = open(os.path.join(BASE, "index.template.html"), encoding="utf-8").read()
data = open(os.path.join(BASE, "assets", "data.json"), encoding="utf-8").read()
# 压缩 JSON
obj = json.loads(data)
compact = json.dumps(obj, separators=(",", ":"))
html = tpl.replace("/*__DATA__*/", compact)
out = os.path.join(BASE, "index.html")
open(out, "w", encoding="utf-8").write(html)
print("built", out, len(html), "chars")
