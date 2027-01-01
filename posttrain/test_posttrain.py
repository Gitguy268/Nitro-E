import io

import torch
from peft import get_peft_model
from PIL import Image

from core.models.transformer_emmdit import EMMDiTTransformer
from posttrain import common, data, finetune
from posttrain.geneval import judge


def test_no_test_prompt_is_in_validation():
    val, test = ({data.plain(p["prompt"]) for p in common.prompts(n)} for n in ("val", "test"))
    assert len(test) == 553 and not val & test


def test_judge():
    cat, dog = ([0, 0, 50, 50], None), ([100, 0, 150, 50], None)
    left = dict(include=[{"class": "dog", "count": 1}, {"class": "cat", "count": 1, "position": ["left of", 0]}])
    assert judge({"cat": [cat], "dog": [dog]}, left) and not judge({"cat": [dog], "dog": [cat]}, left)
    four = dict(include=[{"class": "cat", "count": 4}], exclude=[{"class": "cat", "count": 5}])
    assert judge({"cat": [cat] * 4}, four) and not judge({"cat": [cat] * 5}, four) and not judge({"cat": [cat] * 3}, four)
    red = dict(include=[{"class": "cat", "count": 1, "color": "red"}])
    assert judge({"cat": [(cat[0], "red")]}, red) and not judge({"cat": [(cat[0], "blue")]}, red) and not judge({}, red)


def test_only_whole_square_pictures_are_used():
    def png(w, h):
        out = io.BytesIO()
        Image.new("RGB", (w, h)).save(out, "PNG")
        return out.getvalue()
    assert data.shrink(png(600, 512)) is None and data.shrink(png(256, 256)) is None
    assert Image.open(io.BytesIO(data.shrink(png(1024, 1024)))).size == (512, 512)


def test_amds_lora_continues_and_merge_matches_peft():
    amd = common.amd_lora()
    net = EMMDiTTransformer(sample_size=16).eval()
    base = {k: v.clone() for k, v in net.state_dict().items()}
    wrapped = get_peft_model(net, finetune.config()).eval()
    finetune.set_peft_model_state_dict(wrapped, amd)
    assert amd.keys() == finetune.adapter(wrapped).keys()
    args = dict(encoder_hidden_states=torch.randn(1, 128, 2048), timestep=torch.tensor([500.]), return_dict=False)
    x = torch.randn(1, 32, 16, 16)
    plain = common.transformer(common.merged(base, amd), "cpu", torch.float32)
    assert torch.allclose(wrapped(x, **args)[0], plain(x, **args)[0], atol=1e-4)
