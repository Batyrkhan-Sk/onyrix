"""Review page for picking renders: the curation step for the onyrix-world LoRA.

Builds outputs/review/index.html: every collage render and every LoRA eval image as a thumbnail,
grouped by scene. Click = keep (green), click again = clear. Picks persist in the browser
(localStorage) and are exported as onyrix_world_picks.json.

  python -m onyrix.eval.review                 # build / rebuild the page (keeps existing picks)
  python -m onyrix.eval.review --import F.json # copy picked images into data/world_picks/ with their prompts

Base-model images (rv51 / sd15) are left out: onyrix-world should learn from images that already
have the onyrix-photo look.
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path

from PIL import Image

OUT = Path("outputs/review")
THUMB = 360
EXCLUDE_MODELS = {"rv51", "sd15"}


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def collect() -> list[dict]:
    items = []
    # collage renders: outputs/render/<set>/<job>/d<dn>_s<seed>.png (+ jobs.jsonl with prompts)
    for jobdir in sorted(Path("outputs/render").glob("*/*")):
        if not jobdir.is_dir() or jobdir.name.startswith("_") or jobdir.parent.name.startswith("upscale"):
            continue
        prompts = {(r["denoise"], r["seed"]): r["prompt"] for r in _jsonl(jobdir / "jobs.jsonl")}
        for png in sorted(jobdir.glob("d*_s*.png")):
            dn, seed = png.stem[1:].split("_s")
            items.append({"id": f"{jobdir.parent.name}/{jobdir.name}/{png.stem}", "file": png,
                          "group": f"{jobdir.parent.name} · {jobdir.name}", "label": f"denoise {dn} · seed {seed}",
                          "prompt": prompts.get((float(dn), int(seed)), "")})
    # LoRA eval images (txt2img, no collage)
    for ev in sorted(Path("outputs/eval").glob("*")):
        for g in _jsonl(ev / "generations.jsonl"):
            if g["model"] in EXCLUDE_MODELS:
                continue
            f = ev / g["file"]
            if f.exists():
                items.append({"id": f"{ev.name}/{g['model']}/{f.stem}", "file": f,
                              "group": f"{ev.name} · {g['prompt_id']}", "label": f"{g['model']} · seed {g['seed']}",
                              "prompt": g.get("prompt", g["prompt_id"])})
    return items


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Onyrix · pick renders for onyrix-world</title>
<style>
:root{--bg:#141414;--fg:#e8e6e1;--mut:#8d8a84;--keep:#5fbf72}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,sans-serif}
header{position:sticky;top:0;z-index:2;background:#141414ee;backdrop-filter:blur(6px);padding:12px 20px;
display:flex;gap:16px;align-items:center;border-bottom:1px solid #2a2a2a}
header h1{font-size:15px;margin:0;font-weight:600}#count{color:var(--keep);font-variant-numeric:tabular-nums}
button,label{background:#262626;color:var(--fg);border:1px solid #3a3a3a;border-radius:6px;padding:6px 12px;cursor:pointer;font:inherit}
button:hover{background:#303030}.sp{flex:1}.hint{color:var(--mut);font-size:12px}
section{padding:8px 20px 20px}h2{font-size:13px;font-weight:600;color:var(--mut);margin:18px 0 8px;letter-spacing:.02em}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:8px}
figure{margin:0;position:relative;cursor:pointer;border-radius:6px;overflow:hidden;outline:3px solid transparent;outline-offset:-3px}
figure img{display:block;width:100%;height:220px;object-fit:cover;background:#222}
figure figcaption{position:absolute;inset:auto 0 0 0;padding:16px 6px 4px;font-size:11px;color:#ddd;
background:linear-gradient(transparent,#000a)}
figure.keep{outline-color:var(--keep)}figure.keep::after{content:"✓";position:absolute;top:6px;right:8px;
background:var(--keep);color:#000;border-radius:50%;width:22px;height:22px;display:grid;place-items:center;font-weight:700}
body.only-kept figure:not(.keep){display:none}body.only-kept section:not(:has(figure.keep)){display:none}
#lb{position:fixed;inset:0;background:#000e;display:none;z-index:5;align-items:center;justify-content:center;flex-direction:column;gap:10px}
#lb.on{display:flex}#lb img{max-width:94vw;max-height:84vh}#lb p{max-width:900px;color:#ccc;font-size:12px;margin:0 20px;text-align:center}
</style></head><body>
<header><h1>Pick renders for onyrix-world</h1><span id="count"></span><span class="sp"></span>
<span class="hint">click = keep · space = view large · esc = close</span>
<label><input type="checkbox" id="only"> kept only</label>
<button id="exp">Export picks</button><button id="clr">Clear all</button></header>
__SECTIONS__
<div id="lb"><img alt=""><p></p></div>
<script>
const KEY="onyrix_world_picks_v1";
const picks=new Set(JSON.parse(localStorage.getItem(KEY)||"[]"));
const figs=[...document.querySelectorAll("figure")];
let hover=null;
function sync(){figs.forEach(f=>f.classList.toggle("keep",picks.has(f.dataset.id)));
document.getElementById("count").textContent=picks.size+" kept";localStorage.setItem(KEY,JSON.stringify([...picks]));}
figs.forEach(f=>{f.onclick=()=>{picks.has(f.dataset.id)?picks.delete(f.dataset.id):picks.add(f.dataset.id);sync()};
f.onmouseenter=()=>hover=f;f.onmouseleave=()=>{if(hover===f)hover=null}});
const lb=document.getElementById("lb");
document.addEventListener("keydown",e=>{
if(e.key===" "&&hover&&!lb.classList.contains("on")){e.preventDefault();lb.querySelector("img").src=hover.dataset.full;
lb.querySelector("p").textContent=hover.dataset.prompt;lb.classList.add("on")}
else if(e.key==="Escape"||(e.key===" "&&lb.classList.contains("on"))){e.preventDefault();lb.classList.remove("on")}});
lb.onclick=()=>lb.classList.remove("on");
document.getElementById("only").onchange=e=>document.body.classList.toggle("only-kept",e.target.checked);
document.getElementById("clr").onclick=()=>{if(confirm("Clear all picks?")){picks.clear();sync()}};
document.getElementById("exp").onclick=()=>{const b=new Blob([JSON.stringify({picks:[...picks]},null,1)],{type:"application/json"});
const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download="onyrix_world_picks.json";a.click()};
sync();
</script></body></html>"""


def build() -> Path:
    items = collect()
    (OUT / "thumbs").mkdir(parents=True, exist_ok=True)
    groups: dict[str, list[dict]] = {}
    for it in items:
        thumb = OUT / "thumbs" / (it["id"].replace("/", "__") + ".jpg")
        if not thumb.exists() or thumb.stat().st_mtime < it["file"].stat().st_mtime:
            im = Image.open(it["file"]).convert("RGB")
            im.thumbnail((THUMB, THUMB * 2))
            im.save(thumb, quality=85)
        it["thumb"] = thumb
        groups.setdefault(it["group"], []).append(it)
    rel = lambda p: Path("..", *Path(p).parts[1:]).as_posix() if Path(p).parts[0] == "outputs" else p  # noqa: E731
    secs = []
    for g, its in groups.items():
        figs = "".join(
            f'<figure data-id="{html.escape(it["id"])}" data-full="{html.escape(rel(it["file"]))}" '
            f'data-prompt="{html.escape(it["prompt"])}"><img loading="lazy" src="thumbs/{it["thumb"].name}" alt="">'
            f'<figcaption>{html.escape(it["label"])}</figcaption></figure>' for it in its)
        secs.append(f'<section><h2>{html.escape(g)} · {len(its)}</h2><div class="grid">{figs}</div></section>')
    page = OUT / "index.html"
    page.write_text(PAGE.replace("__SECTIONS__", "\n".join(secs)), encoding="utf-8")
    (OUT / "items.json").write_text(json.dumps([{k: str(v) for k, v in it.items() if k != "thumb"} for it in items],
                                               indent=1), encoding="utf-8")
    print(f"{len(items)} images in {len(groups)} groups -> {page.resolve()}")
    return page


def import_picks(path: Path, dest: Path = Path("data/world_picks")) -> None:
    ids = set(json.loads(path.read_text(encoding="utf-8"))["picks"])
    items = {it["id"]: it for it in json.loads((OUT / "items.json").read_text(encoding="utf-8"))}
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in sorted(ids):
        it = items.get(i)
        if not it:
            print("unknown id (page rebuilt since?):", i)
            continue
        name = i.replace("/", "__") + Path(it["file"]).suffix
        shutil.copy2(it["file"], dest / name)
        rows.append({**it, "source": it["file"], "file": name})
    (dest / "picks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} picks -> {dest}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--import", dest="imp", type=Path, help="picks JSON exported from the page")
    a = ap.parse_args()
    import_picks(a.imp) if a.imp else build()


if __name__ == "__main__":
    main()
