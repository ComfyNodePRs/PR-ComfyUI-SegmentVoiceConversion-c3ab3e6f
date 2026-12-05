"""Chatterbox VC worker (chatterbox venv, MIT): converts a list of segments to the target voice.

Usage: ``worker_chatterboxvc.py manifest.json`` (same format as worker_seedvc).
A failing segment is logged; the orchestrator then reports missing outputs.
"""
from __future__ import annotations

import json
import logging
import random
import sys

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("worker_chatterboxvc")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(manifest_path: str) -> None:
    import torchaudio
    from chatterbox.vc import ChatterboxVC
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    model = ChatterboxVC.from_pretrained(torch.device("cuda"))
    model.set_target_voice(manifest["target"])
    for item in manifest["items"]:
        try:
            set_seed(int(item.get("seed", 0)))
            wav = model.generate(item["src"])
            torchaudio.save(item["out"], wav.cpu(), model.sr)
            log.info("OK %s", item["out"])
        except Exception:
            log.exception("FAILED %s", item["src"])


if __name__ == "__main__":
    main(sys.argv[1])
