"""Shared parts: loading Nitro-E, merging a LoRA, sampling, and prompt encoding."""
import json
from pathlib import Path

import torch
from diffusers import AutoencoderDC, FlowMatchEulerDiscreteScheduler
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from core.models.emmdit_pipeline import EMMDiTPipeline
from core.models.transformer_emmdit import EMMDiTTransformer

REPO = "amd/Nitro-E"
TEXT = "unsloth/Llama-3.2-1B"  # the same weights as meta-llama/Llama-3.2-1B, without the access form
VAE = "mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers"
SCALE = 2  # lora_alpha / r, as in AMD's GRPO adapter
PROMPTS = Path(__file__).parent / "prompts"


def prompts(name):
    return [json.loads(line) for line in open(PROMPTS / f"geneval_{name}.jsonl")]


def amd_lora():
    return load_file(hf_hub_download(REPO, "ckpt_grpo_512px/adapter_model.safetensors"))


def base_weights():
    return load_file(hf_hub_download(REPO, "Nitro-E-512px.safetensors"))


def transformer(weights, device, dtype):
    net = EMMDiTTransformer(sample_size=16, use_sub_attn=True)
    net.load_state_dict(weights)
    return net.to(device, dtype).eval().requires_grad_(False)


def merged(base, lora, scale=SCALE):
    """Base weights with the LoRA added. Keys of `lora` are in PEFT's saved format."""
    out = dict(base)
    for key, a in lora.items():
        if ".lora_A." in key:
            name = key.removeprefix("base_model.model.").replace(".lora_A.", ".")
            b = lora[key.replace(".lora_A.", ".lora_B.")]
            out[name] = base[name].to(a.device) + scale * (b.float() @ a.float())
    return out


def pipeline(device, dtype, net):
    tokenizer = AutoTokenizer.from_pretrained(TEXT)
    tokenizer.pad_token = tokenizer.eos_token
    text = AutoModelForCausalLM.from_pretrained(TEXT, torch_dtype=dtype).to(device).eval().requires_grad_(False)
    vae = AutoencoderDC.from_pretrained(VAE, torch_dtype=dtype).to(device).eval().requires_grad_(False)
    return EMMDiTPipeline(tokenizer, text, vae, net, FlowMatchEulerDiscreteScheduler(1000))


@torch.no_grad()
def encode(pipe, texts, batch=256):
    """Same cleaning, padding and layer as the pipeline uses at inference."""
    device = pipe.text_encoder.device
    return torch.cat([
        pipe.encode_prompt(texts[i:i + batch], False, device=device, clean_caption=True)[0]
        for i in range(0, len(texts), batch)])


@torch.no_grad()
def sample(net, cond, null, noise, steps, cfg):
    """Euler sampling, identical to EMMDiTPipeline but on ready-made embeddings."""
    scheduler = FlowMatchEulerDiscreteScheduler(1000)
    scheduler.set_timesteps(steps)
    sigmas = scheduler.sigmas.tolist()
    x, n = noise.float(), len(noise)
    text = torch.cat([null.expand(n, -1, -1), cond]) if cfg > 1 else cond
    for now, after in zip(sigmas[:-1], sigmas[1:]):
        inp = torch.cat([x, x]) if cfg > 1 else x
        t = torch.full((len(inp),), now * 1000, device=x.device)
        v = net(inp.to(cond.dtype), encoder_hidden_states=text, timestep=t, return_dict=False)[0].float()
        if cfg > 1:
            u, c = v.chunk(2)
            v = u + cfg * (c - u)
        x = x + (after - now) * v
    return x


@torch.no_grad()
def decode(vae, latents, batch=32):
    """Latents to images in [0, 1]."""
    return torch.cat([
        (vae.decode(z.to(vae.dtype) / vae.config.scaling_factor).sample.float() / 2 + 0.5).clamp(0, 1)
        for z in latents.split(batch)])
