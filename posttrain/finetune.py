"""A small LoRA for Nitro-E-512px: continue from AMD's GRPO LoRA and finetune on pictures."""
import time

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

from core.loss import calc_diff_loss

from . import common

TARGETS = ["attn.add_k_proj", "attn.add_q_proj", "attn.add_v_proj", "attn.to_add_out",
           "attn.to_k", "attn.to_out.0", "attn.to_q", "attn.to_v"]


def config():
    return LoraConfig(r=32, lora_alpha=32 * common.SCALE, target_modules=TARGETS)


def adapter(net):
    return {k: v.detach().clone() for k, v in get_peft_model_state_dict(net).items()}


def finetune(pipe, lora, latents, texts, seconds, lr=1e-4, batch=48):
    """Plain flow matching, as in the repository's train.py. Needs about 0.2 GB per picture in a batch. Returns the PEFT network with averaged weights."""
    device = latents.device
    net = get_peft_model(common.transformer(common.base_weights(), device, torch.bfloat16), config()).eval()  # eval only sets the output format
    set_peft_model_state_dict(net, lora)
    trained = [p for p in net.parameters() if p.requires_grad]
    for p in trained:
        p.data = p.data.float()
    opt = torch.optim.AdamW(trained, lr=lr, weight_decay=1e-4)
    average, null = adapter(net), common.encode(pipe, [""])
    start, step, total = time.time(), 0, 0.0
    while (used := (time.time() - start) / seconds) < 1:
        pick = torch.randint(len(texts), (batch,))
        text = common.encode(pipe, [texts[i] for i in pick.tolist()])
        text = torch.where(torch.rand(batch, 1, 1, device=device) < 0.1, null, text)
        x0 = latents[pick.to(device)].float()
        t = torch.randn(batch, device=device).sigmoid()
        noise, s = torch.randn_like(x0), t.view(-1, 1, 1, 1)
        for group in opt.param_groups:  # short warm-up, then down to zero over the time budget
            group["lr"] = lr * min(1, (step + 1) / 20) * (1 - used)
        with torch.autocast(device.type, torch.bfloat16):
            v = net((1 - s) * x0 + s * noise, encoder_hidden_states=text, timestep=t * 1000, return_dict=False)[0]
        loss = calc_diff_loss(v, noise - x0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trained, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step, total = step + 1, total + loss.item()
        now, mix = adapter(net), 1 - min(0.99, step / (step + 10))
        for k in average:
            average[k].lerp_(now[k], mix)
        if step % 50 == 0:
            print(f"step {step} loss {total / 50:.4f} pictures/s {step * batch / (time.time() - start):.0f}", flush=True)
            total = 0.0
    set_peft_model_state_dict(net, average)
    for p in trained:
        p.data = p.data.half()  # halves the file to 19 MB
    return net
