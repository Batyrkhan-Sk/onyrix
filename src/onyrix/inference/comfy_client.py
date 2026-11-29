"""Minimal ComfyUI HTTP client + local server lifecycle.

ComfyUI API: POST /prompt -> prompt_id; GET /history/<id> -> outputs; GET /view -> image bytes.
"""

from __future__ import annotations

import io
import logging
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import requests
from PIL import Image

log = logging.getLogger(__name__)


class ComfyClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 8188):
        self.base = f"http://{host}:{port}"
        self.client_id = uuid.uuid4().hex

    def alive(self) -> bool:
        try:
            return requests.get(f"{self.base}/system_stats", timeout=2).ok
        except requests.RequestException:
            return False

    def system_stats(self) -> dict:
        return requests.get(f"{self.base}/system_stats", timeout=10).json()

    def submit(self, workflow: dict) -> str:
        r = requests.post(f"{self.base}/prompt",
                          json={"prompt": workflow, "client_id": self.client_id}, timeout=30)
        if not r.ok:
            raise RuntimeError(f"ComfyUI rejected workflow: {r.status_code} {r.text[:1000]}")
        return r.json()["prompt_id"]

    def upload_image(self, path: Path, name: str | None = None) -> str:
        """Copy a local image into ComfyUI's input dir; returns the name to use in LoadImage."""
        with open(path, "rb") as f:
            r = requests.post(f"{self.base}/upload/image", timeout=60,
                              files={"image": (name or Path(path).name, f, "image/png")},
                              data={"overwrite": "true"})
        r.raise_for_status()
        j = r.json()
        return f"{j['subfolder']}/{j['name']}" if j.get("subfolder") else j["name"]

    def wait(self, prompt_id: str, timeout: float = 900, poll: float = 0.25) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            h = requests.get(f"{self.base}/history/{prompt_id}", timeout=10).json()
            if prompt_id in h:
                entry = h[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI execution error: {status.get('messages')}")
                if status.get("completed", True):
                    return entry
            time.sleep(poll)
        raise TimeoutError(f"prompt {prompt_id} did not finish in {timeout}s")

    def images(self, history_entry: dict) -> list[Image.Image]:
        out = []
        for node_out in history_entry.get("outputs", {}).values():
            for im in node_out.get("images", []):
                r = requests.get(f"{self.base}/view", params={
                    "filename": im["filename"], "subfolder": im["subfolder"], "type": im["type"]},
                    timeout=30)
                r.raise_for_status()
                out.append(Image.open(io.BytesIO(r.content)).convert("RGB"))
        return out

    def free(self) -> None:
        """Unload models and free VRAM (e.g. before running CLIP scoring in this process)."""
        requests.post(f"{self.base}/free", json={"unload_models": True, "free_memory": True}, timeout=30)


@contextmanager
def comfy_server(comfy_dir: Path, host: str, port: int, output_dir: Path, log_path: Path,
                 extra_args: list[str] | None = None, startup_timeout: float = 240):
    """Start ComfyUI as a subprocess unless one is already listening; stop it on exit."""
    client = ComfyClient(host, port)
    if client.alive():
        log.info("using already-running ComfyUI at %s", client.base)
        yield client
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(comfy_dir / "main.py"), "--listen", host, "--port", str(port),
           "--output-directory", str(output_dir), "--disable-auto-launch", *(extra_args or [])]
    log.info("starting ComfyUI: %s", " ".join(cmd))
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=comfy_dir)
        try:
            deadline = time.monotonic() + startup_timeout
            while not client.alive():
                if proc.poll() is not None:
                    raise RuntimeError(f"ComfyUI exited early (code {proc.returncode}); see {log_path}")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"ComfyUI not ready after {startup_timeout}s; see {log_path}")
                time.sleep(1)
            log.info("ComfyUI ready at %s", client.base)
            yield client
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()


class VramMonitor:
    """Poll nvidia-smi in a background thread and track peak used memory (MiB, whole GPU)."""

    def __init__(self, interval: float = 0.2):
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def used_mib() -> int:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        return int(out.strip().splitlines()[0])

    def _run(self):
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, self.used_mib())
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self.peak = 0
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join()
