"""Train the LoRA on Modal: modal run posttrain/cloud.py   (pictures on a CPU machine, then one short A10 call)"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
SKIP = ["**/__pycache__", "**/._*"]
volume = modal.Volume.from_name("nitro-e-plus", create_if_missing=True)
app = modal.App("nitro-e-plus")


def fetch():
    """Bake the weights into the image, so no GPU second is spent on downloads."""
    from huggingface_hub import hf_hub_download, snapshot_download
    hf_hub_download("amd/Nitro-E", "Nitro-E-512px.safetensors")
    hf_hub_download("amd/Nitro-E", "ckpt_grpo_512px/adapter_model.safetensors")
    snapshot_download("unsloth/Llama-3.2-1B", ignore_patterns=["*.pth", "original/*"])
    snapshot_download("mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers")


def fetch_test():
    import open_clip
    from huggingface_hub import snapshot_download
    snapshot_download("facebook/mask2former-swin-small-coco-instance", ignore_patterns=["*.bin"])
    open_clip.create_model("ViT-L-14-quickgelu", pretrained="openai")


image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", "numpy<2", "diffusers==0.32.2", "transformers==4.49.0", "peft==0.14.0",
                 "accelerate==1.7.0", "huggingface_hub[hf_xet]==0.30.2", "einops", "beautifulsoup4", "ftfy", "safetensors", "sentencepiece", "pillow")
    .run_function(fetch, timeout=1800)
    .pip_install("open-clip-torch==2.32.0", "scipy")
    .run_function(fetch_test, timeout=1800)
    .add_local_dir(ROOT / "core", "/root/core", ignore=SKIP)
    .add_local_dir(ROOT / "posttrain", "/root/posttrain", ignore=SKIP))


@app.function(image=image, cpu=8, memory=8192, timeout=900, volumes={"/vol": volume})
def prep(name):
    from posttrain.data import prepare
    prepare(name, "/vol/images")


@app.function(image=image, gpu="A10", cpu=4, memory=16384, timeout=720, volumes={"/vol": volume}, scaledown_window=2)
def train(seconds):
    import json
    import time

    import torch
    from torchvision.utils import save_image

    from posttrain import common, data, finetune
    from posttrain.geneval import GenEval
    begin = time.time()

    def say(*text):
        print(f"[{time.time() - begin:.0f} s]", *text, flush=True)

    base = {k: v.cuda() for k, v in common.base_weights().items()}
    amd = {k: v.cuda() for k, v in common.amd_lora().items()}
    net = common.transformer(common.merged(base, amd), "cuda", torch.bfloat16)
    pipe, judge, metas = common.pipeline("cuda", torch.bfloat16, net), GenEval("cuda"), common.prompts("val")
    texts = [m["prompt"] for m in metas]
    noise = torch.randn(len(texts), 32, 16, 16, generator=torch.Generator().manual_seed(0)).cuda()
    null = common.encode(pipe, [""])
    mine = common.sample(net, common.encode(pipe, texts[:2]), null, noise[:2], 20, 4.5)
    theirs = pipe(texts[:2], latents=noise[:2].bfloat16(), guidance_scale=4.5, num_inference_steps=20, output_type="latent").images
    say("my sampler against AMD's pipeline, mean difference", (mine - theirs).abs().mean().item(), "of", theirs.abs().mean().item())

    def test(name, model):
        """Both models get the same prompts and the same noise."""
        passed = []
        for i in range(0, len(texts), 64):
            x = common.sample(model, common.encode(pipe, texts[i:i + 64]), null, noise[i:i + 64], 20, 4.5)
            for k, z in enumerate(x.split(16)):
                images = common.decode(pipe.vae, z)
                passed += judge(images, metas[i + 16 * k:i + 16 * k + len(images)])
                if (i // 16 + k) % 5 == 0:
                    save_image(images[:8], f"/vol/{name}-{i // 16 + k}.jpg", nrow=4)
        tags = {}
        for m, p in zip(metas, passed):
            tags.setdefault(m["tag"], []).append(p)
        result = {t: round(sum(p) / len(p), 3) for t, p in tags.items()}
        say(name, json.dumps(dict(result, mean=round(sum(result.values()) / len(result), 3), passed=sum(passed), of=len(passed))))
        return passed

    saved = Path("/vol/latents.pt")  # encoding runs at about 19 pictures a second on an A10, so keep the result
    if not saved.exists():
        torch.save(data.encode_images(pipe.vae, "/vol/images", 3000), saved)
        volume.commit()
    latents, captions = torch.load(saved, map_location="cuda")
    say("encoded", len(captions))
    tuned = finetune.finetune(pipe, amd, latents, captions, seconds)
    tuned.save_pretrained("/vol/lora")
    volume.commit()
    say("saved")
    before = test("amd", net)
    after = test("ours", common.transformer(common.merged(base, finetune.adapter(tuned)), "cuda", torch.bfloat16))
    say("fixed", sum(b > a for a, b in zip(before, after)), "broke", sum(a > b for a, b in zip(before, after)))


@app.local_entrypoint()
def main(seconds: int = 270, pictures: bool = True):
    if pictures:  # --no-pictures reuses the ones already on the volume
        list(prep.map(["geneval_train", "object_2"]))
    train.remote(seconds)
