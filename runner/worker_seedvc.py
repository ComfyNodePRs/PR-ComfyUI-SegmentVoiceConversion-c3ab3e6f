"""Seed-VC worker (seedvc venv, GPL-3.0): converts a list of segments to the target voice.

Usage: ``worker_seedvc.py manifest.json`` with
``{"target": "...wav", "items": [{"src", "out", "seed"}], "diffusion_steps", "inference_cfg_rate"}``.
Must run with the seed-vc repository as working directory (configs/ and checkpoints/).
Settings: 22.05 kHz base model (speech, no F0), unchanged length.
A failing segment is logged; the orchestrator then reports missing outputs.
"""
from __future__ import annotations

import json
import logging
import os
import random
import sys

import numpy as np
import soundfile as sf
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("worker_seedvc")
SEEDVC_SR = 22050


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def convert(wrapper, src: str, target: str, steps: int, cfg_rate: float):
    """``convert_voice`` is a generator: the final signal is the StopIteration value."""
    gen = wrapper.convert_voice(src, target, diffusion_steps=steps, length_adjust=1.0, inference_cfg_rate=cfg_rate,
                                f0_condition=False, auto_f0_adjust=False, pitch_shift=0, stream_output=False)
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        return stop.value


def main(manifest_path: str) -> None:
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    sys.path.insert(0, os.getcwd())
    from seed_vc_wrapper import SeedVCWrapper
    wrapper = SeedVCWrapper()
    for item in manifest["items"]:
        try:
            set_seed(int(item.get("seed", 0)))
            audio = convert(wrapper, item["src"], manifest["target"], int(manifest.get("diffusion_steps", 25)),
                            float(manifest.get("inference_cfg_rate", 0.7)))
            sf.write(item["out"], audio, SEEDVC_SR)
            log.info("OK %s", item["out"])
        except Exception:
            log.exception("FAILED %s", item["src"])


if __name__ == "__main__":
    main(sys.argv[1])
