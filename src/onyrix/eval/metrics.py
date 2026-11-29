"""Automatic image metrics shared by baseline and checkpoint evaluation.

  clip_score   100 * cos(text, image), CLIP ViT-L/14 — prompt adherence (higher = closer)
  aesthetic    LAION predictor on the same embedding (~1..10) — coarse quality signal; biased to
               glossy images, read together with the anti-AI-look review, never alone
  ref_sim      cos(image, its reference image) when the prompt has one — style direction
  element_p    CLIP 2-way P(impossible element present) vs the ordinary version of the scene —
               does the image actually contain the surreal part of the prompt?
  diversity    1 - mean pairwise cosine between images of one prompt (across seeds) — low = repetitive

These are proxies. Final judgement of photorealism / "AI look" still needs human review of grids.
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from ..dataset.aesthetic import load_predictor, score as aesthetic_score
from ..dataset.relevance import Clip


class Scorer:
    def __init__(self, clip_model: str = "openai/clip-vit-large-patch14",
                 aesthetic_weights: Path = Path("models/aesthetic/sac_logos_ava1_l14_linearMSE.pth")):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip = Clip(clip_model, device)
        self.aes = load_predictor(aesthetic_weights)

    def image_embeddings(self, images: list[Image.Image]) -> torch.Tensor:
        return torch.cat([self.clip.images(images[i:i + 16]) for i in range(0, len(images), 16)])

    def score(self, images: list[Image.Image], prompts: list[str],
              refs: list[Image.Image | None] | None = None) -> list[dict]:
        img = self.image_embeddings(images)
        txt = self.clip.texts(prompts)
        aes = aesthetic_score(self.aes, img)
        out = []
        ref_emb = {}
        for i in range(len(images)):
            row = {"clip_score": round(100 * float(img[i] @ txt[i]), 2),
                   "aesthetic": round(float(aes[i]), 3)}
            if refs and refs[i] is not None:
                key = id(refs[i])
                if key not in ref_emb:
                    ref_emb[key] = self.clip.images([refs[i]])[0]
                row["ref_sim"] = round(float(img[i] @ ref_emb[key]), 4)
            out.append(row)
        return out

    def binary_prob(self, img_emb: torch.Tensor, present: str, absent: str, temperature: float = 100.0) -> float:
        """P(present) in a two-way CLIP zero-shot between 'present' and 'absent' descriptions."""
        key = (present, absent)
        if not hasattr(self, "_pair_cache"):
            self._pair_cache = {}
        if key not in self._pair_cache:
            self._pair_cache[key] = self.clip.texts([present, absent])
        logits = temperature * (self._pair_cache[key] @ img_emb.float())
        return round(float(logits.softmax(-1)[0]), 4)

    @staticmethod
    def diversity(embs: torch.Tensor) -> float:
        n = embs.shape[0]
        if n < 2:
            return 0.0
        sims = embs @ embs.T
        mean_off_diag = (sims.sum() - sims.diag().sum()) / (n * (n - 1))
        return round(1 - float(mean_off_diag), 4)
