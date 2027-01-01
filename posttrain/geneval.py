"""A GenEval-style check with the Hugging Face port of its detector (Mask2Former Swin-S, COCO).

`relative_position` and `judge` follow https://github.com/djghosh13/geneval (MIT, Copyright (c) 2023 Dhruba Ghosh).
Scores are comparable with each other, not with published GenEval numbers.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import normalize, resize

from .common import PROMPTS

COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white"]
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def relative_position(a, b):
    boxes = np.array([a, b], dtype=float).reshape(2, 2, 2)
    center_a, center_b = boxes.mean(axis=-2)
    dim_a, dim_b = np.abs(np.diff(boxes, axis=-2))[..., 0, :]
    offset = center_a - center_b
    revised = np.maximum(np.abs(offset) - 0.1 * (dim_a + dim_b), 0) * np.sign(offset)
    if np.all(np.abs(revised) < 1e-3):
        return set()
    dx, dy = revised / np.linalg.norm(offset)
    return {name for name, yes in (("left of", dx < -0.5), ("right of", dx > 0.5), ("above", dy < -0.5), ("below", dy > 0.5)) if yes}


def judge(objects, meta):
    """objects: {class: [(box, color), ...]}, most confident first. GenEval's rule: everything asked for is there."""
    groups = []
    for req in meta["include"]:
        want = req["count"]
        found = objects.get(req["class"], [])[:want]
        matched = len(found) == want
        if matched and "color" in req:
            matched = all(color == req["color"] for _, color in found)
        if matched and "position" in req:
            relation, target = req["position"]
            matched = groups[target] is not None and all(
                relation in relative_position(box, other) for box, _ in found for other, _ in groups[target])
        groups.append(found if matched else None)
    return None not in groups and all(len(objects.get(r["class"], [])) < r["count"] for r in meta.get("exclude", []))


class GenEval:
    def __init__(self, device, size=800):
        import open_clip
        from transformers import Mask2FormerForUniversalSegmentation
        self.device, self.size = device, size
        self.net = Mask2FormerForUniversalSegmentation.from_pretrained("facebook/mask2former-swin-small-coco-instance").to(device).eval()
        self.clip, _, _ = open_clip.create_model_and_transforms("ViT-L-14-quickgelu", pretrained="openai", device=device)
        self.tokenize = open_clip.get_tokenizer("ViT-L-14-quickgelu")
        self.names = [line.strip() for line in open(PROMPTS / "object_names.txt")]
        self.heads = {}

    @torch.no_grad()
    def head(self, name):
        if name not in self.heads:
            rows = []
            for c in COLORS:
                text = self.tokenize([f"a photo of a {c} {name}", f"a photo of a {c}-colored {name}", f"a photo of a {c} object"])
                e = F.normalize(self.clip.encode_text(text.to(self.device)), dim=-1).mean(0)
                rows.append(F.normalize(e, dim=-1))
            self.heads[name] = torch.stack(rows, 1)
        return self.heads[name]

    @torch.no_grad()
    def detect(self, images):
        x = normalize(resize(images, [self.size, self.size], antialias=True), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        with torch.autocast("cuda", torch.bfloat16, enabled=images.is_cuda):
            out = self.net(pixel_values=x)
        probs = out.class_queries_logits.float().softmax(-1)[..., :-1]
        masks = F.interpolate(out.masks_queries_logits.float(), images.shape[-2:], mode="bilinear", align_corners=False)
        on = masks > 0
        quality = (masks.sigmoid() * on).sum((2, 3)) / (on.sum((2, 3)) + 1e-6)
        return probs * quality[..., None], on

    @torch.no_grad()
    def __call__(self, images, metas):
        """images: (N, 3, H, W) in [0, 1]. Returns pass or fail per picture."""
        scores, masks = self.detect(images)
        found, crops, owners = [], [], []
        for i, meta in enumerate(metas):
            limit, objects = (0.9 if meta["tag"] == "counting" else 0.3), {}
            need_color = {r["class"] for r in meta["include"] if "color" in r}
            for name in {r["class"] for r in meta["include"] + meta.get("exclude", [])}:
                row = scores[i, :, self.names.index(name)]
                for q in row.argsort(descending=True)[:16].tolist():
                    if row[q] <= limit:
                        break
                    ys, xs = masks[i, q].any(1).nonzero()[:, 0], masks[i, q].any(0).nonzero()[:, 0]
                    if not len(ys):
                        continue
                    box = [xs[0].item(), ys[0].item(), xs[-1].item() + 1, ys[-1].item() + 1]
                    objects.setdefault(name, []).append([box, None])
                    if name in need_color:
                        crops.append(self.crop(images[i], masks[i, q], box))
                        owners.append((objects[name][-1], name))
            found.append(objects)
        if crops:
            e = F.normalize(self.clip.encode_image(normalize(torch.stack(crops), CLIP_MEAN, CLIP_STD)), dim=-1)
            for feature, (item, name) in zip(e, owners):
                item[1] = COLORS[(feature @ self.head(name)).argmax().item()]
        return [judge(o, m) for o, m in zip(found, metas)]

    @staticmethod
    def crop(image, mask, box):
        """Object on GenEval's grey (#999), centre square of its box, 224 px."""
        x0, y0, x1, y1 = box
        cut = torch.where(mask, image, 0.6)[:, y0:y1, x0:x1]
        side = min(cut.shape[1:])
        top, left = (cut.shape[1] - side) // 2, (cut.shape[2] - side) // 2
        return resize(cut[:, top:top + side, left:left + side], [224, 224], antialias=True).clamp(0, 1)
