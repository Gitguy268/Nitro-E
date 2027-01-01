# Copyright (c) 2025 Advanced Micro Devices, Inc. All Rights Reserved.
# SPDX-License-Identifier:  [MIT]

import torch
from core.models.emmdit_pipeline import EMMDiTPipeline
from transformers import AutoModelForCausalLM,AutoTokenizer
from diffusers import FlowMatchEulerDiscreteScheduler
from safetensors.torch import load_file
from diffusers import AutoencoderDC
from core.models.transformer_emmdit import EMMDiTTransformer
from huggingface_hub import hf_hub_download
from huggingface_hub import snapshot_download
import os

def init_pipe(device, dtype, resolution, repo_name, ckpt_name, ckpt_path_grpo=None, lora=None, text_encoder_name='unsloth/Llama-3.2-1B'):
    """lora: a LoRA adapter as a Hugging Face repo id or a local folder. ckpt_path_grpo: a LoRA folder inside repo_name.
    text_encoder_name: an ungated copy of meta-llama/Llama-3.2-1B, which works here too if you have access."""
    tokenizer = AutoTokenizer.from_pretrained(text_encoder_name)
    tokenizer.pad_token = tokenizer.eos_token

    text_encoder = AutoModelForCausalLM.from_pretrained(text_encoder_name, torch_dtype=dtype)
    text_encoder.to(device)

    scheduler = FlowMatchEulerDiscreteScheduler(1000)

    vae = AutoencoderDC.from_pretrained(f"mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers", torch_dtype=dtype).to(device).eval()
    if resolution == 1024:
        transformer = EMMDiTTransformer(sample_size=resolution//32, use_sub_attn=False)
    else:
    	transformer = EMMDiTTransformer(sample_size=resolution//32, use_sub_attn=True)
    transformer.eval() 
    state_dict = load_file(hf_hub_download(repo_name, ckpt_name)) 
    transformer.load_state_dict(state_dict)
    if ckpt_path_grpo is not None:
        lora = os.path.join(snapshot_download(repo_id=repo_name, allow_patterns=f'{ckpt_path_grpo}/*'), ckpt_path_grpo)
    if lora is not None:
        from peft import PeftModel
        transformer = PeftModel.from_pretrained(transformer, lora, is_trainable=False)
        transformer = transformer.merge_and_unload()
        
    transformer = transformer.to(device).to(dtype)    
    pipe = EMMDiTPipeline(tokenizer, text_encoder, vae, transformer, scheduler)
    
    return pipe
    
