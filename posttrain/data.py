"""BLIP3o-60k (Apache-2.0) to 512 px JPEGs on a CPU machine, then to DC-AE latents on the GPU."""
import io
import json
import random
import re
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from .common import prompts

URL = "https://huggingface.co/datasets/BLIP3o/BLIP3o-60k/resolve/main/"


def plain(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def shrink(raw):
    """Square pictures only: a centre crop can cut off objects that the caption counts."""
    from PIL import Image
    image = Image.open(io.BytesIO(raw))
    if image.width != image.height or image.width < 512:
        return None
    image.draft("RGB", (512, 512))
    out = io.BytesIO()
    image.convert("RGB").resize((512, 512), Image.LANCZOS).save(out, "JPEG", quality=95)
    return out.getvalue()


def prepare(name, folder):
    """Stream one archive, without storing it."""
    test = {plain(p["prompt"]) for p in prompts("test") + prompts("val")}
    seen, dropped, jobs, texts = 0, 0, {}, {}
    with ThreadPoolExecutor(8) as pool, urllib.request.urlopen(f"{URL}{name}.tar") as web, \
            tarfile.open(fileobj=web, mode="r|", bufsize=1 << 20) as tar:
        for member in tar:
            if not member.isfile():
                continue
            key, _, kind = member.name.rpartition(".")
            raw = tar.extractfile(member).read()
            if kind == "txt":
                texts[key] = raw.decode("utf-8", "replace").strip()
            elif kind in ("jpg", "jpeg", "png"):
                jobs[key] = pool.submit(shrink, raw)
                seen += 1
        rows = []
        for key, job in jobs.items():
            text, image = texts.get(key), job.result()
            if text and plain(text) in test:
                dropped += 1
            elif text and image:
                rows.append((text, image))
    Path(folder).mkdir(parents=True, exist_ok=True)
    torch.save(rows, f"{folder}/{name}.pt")
    print(json.dumps(dict(archive=name, images=seen, kept=len(rows), test_prompts_removed=dropped)), flush=True)


@torch.no_grad()
def encode_images(vae, folder, count):
    import numpy as np
    from torchvision.io import ImageReadMode, decode_jpeg
    rows = [row for path in sorted(Path(folder).glob("*.pt")) for row in torch.load(path, weights_only=False)]
    rows = random.Random(0).sample(rows, min(count, len(rows)))
    latents = []
    for i in range(0, len(rows), 8):
        raw = [torch.from_numpy(np.frombuffer(r[1], np.uint8).copy()) for r in rows[i:i + 8]]
        x = torch.stack(decode_jpeg(raw, ImageReadMode.RGB, device=vae.device)).to(vae.dtype) / 127.5 - 1
        latents.append((vae.encode(x).latent * vae.config.scaling_factor).half())
    return torch.cat(latents), [r[0] for r in rows]
