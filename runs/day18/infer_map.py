import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from finetune_demo.finetune_demo import chat as generate
from sat.model.cached_autoregressive_model import CachedAutoregressiveMixin
from sat.model.finetune.lora2 import LoraMixin
from utils.models import FineTuneTrainCogVLMModel
from utils.utils import get_image_processor, llama2_text_processor, llama2_tokenizer

BASE = "/data/models/cogvlm-base-490"
TOKENIZER = "/data/models/vicuna-7b-v1.5"
DELTA = ROOT / "checkpoints/day17-short/finetune-cogvlm-base-490-11-26-22-44/10/mp_rank_00_model_states.pt"
PROMPT = "This is a map. Describe its content in detail."
DESCRIPTION_PREFIX = "The map depicts"


def restore_delta(model, model_args):
    model.add_mixin("lora", LoraMixin(model_args.num_layers, 10, layer_range=None), reinit=True)
    visual = model.get_mixin("eva").vit_model
    visual.add_mixin("lora", LoraMixin(model_args.eva_args["num_layers"], 10, layer_range=None), reinit=True)
    saved = torch.load(DELTA, map_location="cpu")["module"]
    current = model.state_dict()
    incompatible = [name for name, tensor in saved.items()
                    if name not in current or current[name].shape != tensor.shape]
    if len(saved) != 797 or incompatible:
        raise RuntimeError(f"检查点结构不匹配：{len(saved)} 条，{incompatible[:5]}")
    model.load_state_dict(saved, strict=False)
    mismatch = [name for name, tensor in saved.items()
                if not torch.equal(current[name].cpu(), tensor.to(current[name].dtype))]
    if mismatch:
        raise RuntimeError(f"加载后数值不匹配：{mismatch[:5]}")
    print(f"增量权重核对通过：{len(saved)} 条", flush=True)


def describe(model, tokenizer, process_text, vision, prompt, mode):
    # 与训练内置评估同样从训练格式截取上下文，只解码后续生成。
    batch = process_text("", "<EOI>" + prompt)
    context = int(batch["context_length"].item())
    device = next(model.parameters()).device
    tokens = batch["input_ids"][:, :context].to(device)
    masks = {key: batch[key][:, :context].to(device)
             for key in ("vision_expert_mask", "image_embed_mask", "image_rope_mask")}
    torch.manual_seed(2023)
    output = generate(model, tokenizer, tokens, max_length=context + 160, **masks, **vision)
    ids = torch.as_tensor(output[0][context:]).cpu().tolist()
    description = tokenizer.decode(ids, skip_special_tokens=True).strip()
    print(f"{mode}：{len(ids)} 个新 token，描述 = {description!r}", flush=True)
    return {"mode": mode, "prompt": prompt, "new_token_ids": ids, "description": description}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=ROOT / "data/MapTrain/Map_samples/12_38.jpg")
    options = parser.parse_args()
    with Image.open(options.image) as image:
        rgb = image.convert("RGB")
    args = argparse.Namespace(
        deepspeed=None, local_rank=0, rank=0, world_size=1, model_parallel_size=1,
        mode="inference", skip_init=True, use_gpu_initialization=True, device="cuda",
        bf16=True, fp16=False, use_lora=False, use_qlora=False, use_ptuning=False,
        lora_rank=10, layer_range=None,
    )
    model, model_args = FineTuneTrainCogVLMModel.from_pretrained(BASE, args=args, url="local")
    tokenizer = llama2_tokenizer(TOKENIZER, signal_type="base")
    process_text = llama2_text_processor(tokenizer, max_target_length=1536, image_length=model_args.image_length)
    image_processor = get_image_processor(model_args.eva_args["image_size"][0])
    device = next(model.parameters()).device
    vision = {}
    for key, value in image_processor(rgb).items():
        if isinstance(value, torch.Tensor):
            value = value.to(device=device, dtype=torch.bfloat16 if value.is_floating_point() else value.dtype)
        vision["vision_" + key] = value

    model.add_mixin("auto-regressive", CachedAutoregressiveMixin())
    model.eval()
    results = []
    with torch.no_grad():
        results.append(describe(model, tokenizer, process_text, vision, PROMPT, "基础模型／训练指令"))
        results.append(describe(model, tokenizer, process_text, vision, "", "基础模型／图像续写"))
        results.append(describe(model, tokenizer, process_text, vision, DESCRIPTION_PREFIX, "基础模型／描述前缀"))

    restore_delta(model, model_args)
    model.eval()
    with torch.no_grad():
        results.append(describe(model, tokenizer, process_text, vision, PROMPT, "微调模型／训练指令"))
        results.append(describe(model, tokenizer, process_text, vision, "", "微调模型／图像续写"))
        results.append(describe(model, tokenizer, process_text, vision, DESCRIPTION_PREFIX, "微调模型／描述前缀"))
        results.append(describe(model, tokenizer, process_text, vision, PROMPT + " " + DESCRIPTION_PREFIX, "微调模型／指令和描述前缀"))

    result_path = Path(__file__).with_name("map_inference_result.json")
    result_path.write_text(json.dumps({"image": str(options.image), "runs": results},
                                      ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"结果已保存：{result_path}", flush=True)
    if not any(run["description"] for run in results if run["mode"].startswith("微调模型")):
        raise SystemExit("微调模型没有生成有效文本")


if __name__ == "__main__":
    main()
