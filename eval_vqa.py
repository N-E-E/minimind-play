import argparse
import json
import os
import warnings

import torch
from PIL import Image
from transformers import AutoTokenizer, AutoModelForCausalLM

from model.model_vlm import MiniMindVLM, VLMConfig
from trainer.trainer_utils import setup_seed

warnings.filterwarnings("ignore")


def load_json_or_jsonl(path: str):
    """
    Supports:
      - .json: a list of dicts
      - .jsonl: one dict per line
    """
    with open(path, "r", encoding="utf-8") as f:
        first = f.read(1)
        f.seek(0)
        if first == "[":
            return json.load(f)
        # jsonl
        items = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
        return items


def init_model(args):
    tokenizer = AutoTokenizer.from_pretrained(args.load_from)

    if "model" in args.load_from:
        moe_suffix = "_moe" if args.use_moe else ""
        ckp = f"./{args.save_dir}/{args.weight}_{args.hidden_size}{moe_suffix}.pth"
        model = MiniMindVLM(
            VLMConfig(
                hidden_size=args.hidden_size,
                num_hidden_layers=args.num_hidden_layers,
                use_moe=bool(args.use_moe),
            ),
            vision_model_path=args.vision_model_path,
        )
        state_dict = torch.load(ckp, map_location=args.device)
        # avoid loading cached masks/buffers that may mismatch between configs
        model.load_state_dict({k: v for k, v in state_dict.items() if "mask" not in k}, strict=False)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
        model.vision_encoder, model.processor = MiniMindVLM.get_vision_model(args.vision_model_path)

    preprocess = model.processor
    model = model.eval().to(args.device)

    trainable_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"VLM模型参数(可训练): {trainable_m:.2f} M(illion)")
    return model, tokenizer, preprocess


def extract_qa(sample: dict):
    """
    Expected sample format:
    {
      "conversations": [{"role":"user","content":"...<image>"}, {"role":"assistant","content":"..."}],
      "image": "xxx.jpg"
    }
    """
    conv = sample.get("conversations", [])
    user = next((x for x in conv if x.get("role") == "user"), None)
    assistant = next((x for x in conv if x.get("role") == "assistant"), None)

    if user is None or assistant is None:
        raise ValueError("Bad sample: missing user/assistant in conversations")

    question = user.get("content", "")
    answer = assistant.get("content", "")
    image_name = sample.get("image", "")
    if not image_name:
        raise ValueError("Bad sample: missing image filename")
    return question, answer, image_name


@torch.inference_mode()
def generate_answer(model, tokenizer, preprocess, question: str, image_path: str, args):
    image = Image.open(image_path).convert("RGB")
    pixel_values = MiniMindVLM.image2tensor(image, preprocess).to(args.device).unsqueeze(0)

    # Replace <image> with fixed-length placeholder token string used by the model
    # (e.g. '@' * 64)
    image_token = model.params.image_special_token
    user_text = question.replace("<image>", image_token)

    messages = [{"role": "user", "content": user_text}]
    inputs_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(inputs_text, return_tensors="pt", truncation=True).to(args.device)

    gen_ids = model.generate(
        inputs=inputs["input_ids"],
        attention_mask=inputs.get("attention_mask", None),
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        top_p=args.top_p,
        temperature=args.temperature,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pixel_values=pixel_values,
    )

    # decode only newly generated part
    prompt_len = inputs["input_ids"].shape[1]
    out_text = tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True)
    return out_text.strip()


def main():
    parser = argparse.ArgumentParser(description="MiniMind-V VQA Eval")
    parser.add_argument("--load_from", default="model", type=str, help="模型加载路径（model=原生torch权重，其他=transformers格式）")
    parser.add_argument("--save_dir", default="out", type=str, help="torch权重目录")
    parser.add_argument("--weight", default="sft_vlm", type=str, help="torch权重前缀（pretrain_vlm, sft_vlm）")
    parser.add_argument("--hidden_size", default=512, type=int)
    parser.add_argument("--num_hidden_layers", default=8, type=int)
    parser.add_argument("--use_moe", default=0, type=int, choices=[0, 1])
    parser.add_argument("--vision_model_path", default="./model/vision_model/clip-vit-base-patch16", type=str)

    parser.add_argument("--dataset_json", default="./dataset/simplevqa_filtered.jsonl", type=str, help="json 或 jsonl")
    parser.add_argument("--image_dir", default="./dataset/simplevqa_images_filtered", type=str)
    parser.add_argument("--out_json", default="./simplevqa_eval_outputs.json", type=str)

    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", type=str)
    parser.add_argument("--seed", default=2026, type=int)

    parser.add_argument("--max_new_tokens", default=128, type=int)
    parser.add_argument("--do_sample", default=True, type=lambda x: str(x).lower() in ("1", "true", "yes"))
    parser.add_argument("--temperature", default=0.7, type=float)
    parser.add_argument("--top_p", default=0.9, type=float)

    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)

    model, tokenizer, preprocess = init_model(args)
    samples = load_json_or_jsonl(args.dataset_json)

    results = []
    total = len(samples)
    for idx, sample in enumerate(samples):
        setup_seed(args.seed)

        try:
            question, gt, image_name = extract_qa(sample)
        except Exception as e:
            results.append(
                {
                    "image": sample.get("image", ""),
                    "groundtruth": "",
                    "output": "",
                    "error": f"parse_error: {e}",
                }
            )
            continue

        image_path = os.path.join(args.image_dir, image_name)
        if not os.path.exists(image_path):
            results.append(
                {
                    "image": image_name,
                    "groundtruth": gt,
                    "output": "",
                    "error": f"missing_image: {image_path}",
                }
            )
            continue

        try:
            out = generate_answer(model, tokenizer, preprocess, question, image_path, args)
            results.append({"image": image_name, "groundtruth": gt, "output": out})
        except Exception as e:
            results.append({"image": image_name, "groundtruth": gt, "output": "", "error": str(e)})

        if (idx + 1) % 50 == 0 or (idx + 1) == total:
            print(f"processed {idx+1}/{total}")

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Saved: {args.out_json} (count={len(results)})")


if __name__ == "__main__":
    main()