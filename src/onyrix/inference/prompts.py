"""Prompt-only test with FLUX.2 klein: take the prompts of a render config, no geometry, no LoRA.

Used to compare base models on the real goal (impossible scenes from text alone).

  python -m onyrix.inference.prompts --config configs/render/colossal_v0.yaml --out outputs/render/colossal_v0_klein
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import yaml

from .comfy_client import VramMonitor, comfy_server
from .workflows import KleinSpec, klein


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--jobs", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int, default=[11])
    ap.add_argument("--size", nargs=2, type=int, default=[832, 1216])
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    c = cfg["comfy"]
    a.out.mkdir(parents=True, exist_ok=True)
    with comfy_server(Path(c["dir"]).resolve(), c["host"], c["port"], (a.out / "_comfy_output").resolve(),
                      a.out / "comfyui.log", c.get("extra_args")) as client:
        for j in cfg["jobs"]:
            if a.jobs and j["name"] not in a.jobs:
                continue
            for seed in a.seeds:
                dest = a.out / f"{j['name']}_s{seed}.png"
                if dest.exists():
                    continue
                prompt = " ".join(j["prompt"].split())
                t0 = time.perf_counter()
                with VramMonitor() as vm:
                    e = client.wait(client.submit(klein(KleinSpec(prompt=prompt, seed=seed, width=a.size[0],
                                                                  height=a.size[1]))), timeout=1800)
                im = next(i for o in e["outputs"].values() for i in o.get("images", []))
                shutil.copy2(a.out / "_comfy_output" / im["subfolder"] / im["filename"], dest)
                rec = {"job": j["name"], "seed": seed, "prompt": prompt, "seconds": round(time.perf_counter() - t0, 1),
                       "peak_vram_mib": vm.peak}
                with (a.out / "jobs.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(rec["job"], seed, rec["seconds"], "s", rec["peak_vram_mib"], "MiB", flush=True)


if __name__ == "__main__":
    main()
