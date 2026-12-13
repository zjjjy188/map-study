import argparse
import json
import sys
import zipfile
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


def restore_delta(model, model_args, delta, lora_rank):
    model.add_mixin("lora", LoraMixin(model_args.num_layers, lora_rank, layer_range=None), reinit=True)
    visual = model.get_mixin("eva").vit_model
    visual.add_mixin("lora", LoraMixin(model_args.eva_args["num_layers"], lora_rank, layer_range=None), reinit=True)
    saved = torch.load(delta, map_location="cpu")["module"]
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


def prepare_vision(path, image_processor, device):
    with Image.open(path) as image:
        processed = image_processor(image.convert("RGB"))
    vision = {}
    for key, value in processed.items():
        if isinstance(value, torch.Tensor):
            value = value.to(device=device, dtype=torch.bfloat16 if value.is_floating_point() else value.dtype)
        vision["vision_" + key] = value
    return vision


def run_manifest(options, items, model, tokenizer, process_text, image_processor, device):
    prompts = {"A": PROMPT}
    if options.paired:
        prompts.update(B=PROMPT + " " + DESCRIPTION_PREFIX, A_repeat=PROMPT)
    counts = dict.fromkeys(prompts, 0)
    original_tokens = {}
    matches = 0
    with options.output.open("x", encoding="utf-8") as output, torch.no_grad():
        for group, prompt in prompts.items():
            mode = "微调模型／指令和描述前缀" if group == "B" else "微调模型／论文原提示"
            for item in items:
                image = item["image"]
                vision = prepare_vision(ROOT / image, image_processor, device)
                result = describe(model, tokenizer, process_text, vision, prompt, mode)
                result.update(image=image, split=item["split"], group=group,
                              checkpoint=str(options.delta), lora_rank=options.lora_rank)
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()
                counts[group] += bool(result["description"])
                if group == "A":
                    original_tokens[image] = result["new_token_ids"]
                elif group == "A_repeat":
                    matches += original_tokens[image] == result["new_token_ids"]
    print(f"论文原提示：{counts['A']}/{len(items)} 张生成非空描述", flush=True)
    print(f"结果已保存：{options.output}", flush=True)
    if options.paired:
        archive = options.output.with_suffix(".zip")
        summary = {"images": len(items), "nonempty": counts, "repeat_token_matches": matches}
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as bundle:
            for path in (options.output, options.manifest, Path(__file__)):
                bundle.write(path, path.name)
            bundle.writestr("summary.json", json.dumps(summary, indent=2))
        print(f"实验汇总：A 非空 {counts['A']}/{len(items)}，B 非空 {counts['B']}/{len(items)}，"
              f"A 复跑 token 一致 {matches}/{len(items)}", flush=True)
        print(f"下载文件：{archive}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--image", type=Path, default=ROOT / "data/MapTrain/Map_samples/12_38.jpg")
    inputs.add_argument("--manifest", type=Path)
    parser.add_argument("--delta", type=Path, default=DELTA)
    parser.add_argument("--lora-rank", type=int, default=10)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--paired", action="store_true")
    options = parser.parse_args()
    if options.paired and options.manifest is None:
        parser.error("双组实验需要指定 --manifest")
    if not options.delta.is_file():
        parser.error(f"找不到检查点：{options.delta}")
    if options.manifest is not None:
        manifest = json.loads(options.manifest.read_text(encoding="utf-8-sig"))
        items = manifest["items"]
        if manifest["prompt"] != PROMPT or not items:
            parser.error("评测清单必须包含论文原提示和至少一张图")
        for item in items:
            if not (ROOT / item["image"]).is_file():
                parser.error(f"找不到评测图片：{item['image']}")
        options.output = options.output or options.manifest.with_suffix(".results.jsonl")
        if options.paired and (options.output.suffix != ".jsonl" or options.output.with_suffix(".zip").exists()):
            parser.error("请使用新的 .jsonl 输出路径，避免覆盖已有结果包")
        if options.output.exists():
            parser.error(f"输出已存在，请通过 --output 选择新路径：{options.output}")
    args = argparse.Namespace(
        deepspeed=None, local_rank=0, rank=0, world_size=1, model_parallel_size=1,
        mode="inference", skip_init=True, use_gpu_initialization=True, device="cuda",
        bf16=True, fp16=False, use_lora=False, use_qlora=False, use_ptuning=False,
        lora_rank=options.lora_rank, layer_range=None,
    )
    model, model_args = FineTuneTrainCogVLMModel.from_pretrained(BASE, args=args, url="local")
    tokenizer = llama2_tokenizer(TOKENIZER, signal_type="base")
    process_text = llama2_text_processor(tokenizer, max_target_length=1536, image_length=model_args.image_length)
    image_processor = get_image_processor(model_args.eva_args["image_size"][0])
    device = next(model.parameters()).device
    model.add_mixin("auto-regressive", CachedAutoregressiveMixin())
    model.eval()
    if options.manifest is not None:
        restore_delta(model, model_args, options.delta, options.lora_rank)
        model.eval()
        run_manifest(options, items, model, tokenizer, process_text, image_processor, device)
        return

    vision = prepare_vision(options.image, image_processor, device)
    results = []
    with torch.no_grad():
        results.append(describe(model, tokenizer, process_text, vision, PROMPT, "基础模型／训练指令"))
        results.append(describe(model, tokenizer, process_text, vision, "", "基础模型／图像续写"))
        results.append(describe(model, tokenizer, process_text, vision, DESCRIPTION_PREFIX, "基础模型／描述前缀"))

    restore_delta(model, model_args, options.delta, options.lora_rank)
    model.eval()
    with torch.no_grad():
        results.append(describe(model, tokenizer, process_text, vision, PROMPT, "微调模型／训练指令"))
        results.append(describe(model, tokenizer, process_text, vision, "", "微调模型／图像续写"))
        results.append(describe(model, tokenizer, process_text, vision, DESCRIPTION_PREFIX, "微调模型／描述前缀"))
        results.append(describe(model, tokenizer, process_text, vision, PROMPT + " " + DESCRIPTION_PREFIX, "微调模型／指令和描述前缀"))

    result_path = options.output or Path(__file__).with_name("map_inference_result.json")
    result_path.write_text(json.dumps({"image": str(options.image), "runs": results},
                                      ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"结果已保存：{result_path}", flush=True)
    if not any(run["description"] for run in results if run["mode"].startswith("微调模型")):
        raise SystemExit("微调模型没有生成有效文本")


if __name__ == "__main__":
    main()
