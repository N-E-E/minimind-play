import argparse
import json
from collections import defaultdict

import jieba

from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider


def normalize_text_zh(text, jieba_cut):
    # 中文：jieba 分词后用空格拼接，便于 BLEU/CIDEr 计算
    text = (text or "").strip()
    return " ".join(jieba_cut(text))


def normalize_text_en(text):
    # 英文：保持原样，让 PTBTokenizer 去处理
    return (text or "").strip()


def _strip_json_line_comments(s: str) -> str:
    # 兼容你文件里可能存在的 `// ...` 行注释（例如 vscode 展示时的 filepath 行）
    lines = []
    for line in s.splitlines():
        if line.lstrip().startswith("//"):
            continue
        lines.append(line)
    return "\n".join(lines)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    raw = _strip_json_line_comments(raw)
    return json.loads(raw)


def parse_items(data):
    """
    你的实际格式（每条样本）：
      {
        "image": "...jpg",
        "groundtruth": "...",
        "output": "..."
      }

    返回: List[(id, pred, refs)]
      - id: 用 image 作为 id（更稳定）
      - pred: output
      - refs: [groundtruth]
    """
    if not isinstance(data, list):
        raise ValueError("JSON 顶层必须是 list")

    parsed = []
    for i, it in enumerate(data):
        if not isinstance(it, dict):
            continue
        image_id = it.get("image") or str(i)
        pred = it.get("output", "")
        gt = it.get("groundtruth", "")

        pred = "" if pred is None else str(pred)
        gt = "" if gt is None else str(gt)

        gt = gt.strip()
        if not gt:
            # 没有参考答案则跳过（CIDEr 必须要 refs）
            continue

        parsed.append((image_id, pred, [gt]))
    return parsed


def build_coco_format(parsed, lang="zh"):
    """
    返回 gts/res:
      gts[id] = [{"caption": ref1}, ...]
      res[id] = [{"caption": pred}]
    """
    if lang == "zh":
        jieba_cut = jieba.lcut
        norm_pred = lambda x: normalize_text_zh(x, jieba_cut)
        norm_ref = lambda x: normalize_text_zh(x, jieba_cut)
    else:
        norm_pred = normalize_text_en
        norm_ref = normalize_text_en

    gts = {}
    res = {}
    for _id, pred, refs in parsed:
        gts[_id] = [{"caption": norm_ref(r)} for r in refs]
        res[_id] = [{"caption": norm_pred(pred)}]
    return gts, res


def _to_scorer_format(coco_like):
    """
    将 PTBTokenizer 期望的格式：
      {id: [{"caption": "..."} , ...]}
    转为 BLEU/CIDEr scorer 期望的格式：
      {id: ["...", ...]}
    """
    out = {}
    for k, v in coco_like.items():
        out[k] = [x["caption"] for x in v]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="评估输入json（list[{image,groundtruth,output}])")
    ap.add_argument("--lang", default="zh", choices=["zh", "en"], help="zh: jieba分词; en: 原文")
    args = ap.parse_args()

    data = load_json(args.json)
    parsed = parse_items(data)
    gts, res = build_coco_format(parsed, lang=args.lang)

    if len(gts) == 0:
        raise RuntimeError("没有可评测样本：请检查是否存在 groundtruth 字段且非空")

    # --- 不依赖 Java：直接使用已分词(zh)或原文(en)的 caption 字符串 ---
    gts_scorer = _to_scorer_format(gts)
    res_scorer = _to_scorer_format(res)

    bleu_scorer = Bleu(4)
    bleu_score, _ = bleu_scorer.compute_score(gts_scorer, res_scorer)  # [B1,B2,B3,B4]

    cider_scorer = Cider()
    cider_score, _ = cider_scorer.compute_score(gts_scorer, res_scorer)

    print(f"#samples used: {len(gts_scorer)}")
    print(f"CIDEr:  {cider_score:.6f}")
    print(f"BLEU-4: {bleu_score[3]:.6f}")


if __name__ == "__main__":
    main()