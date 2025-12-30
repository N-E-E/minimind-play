import argparse
import json
import re
from typing import List, Tuple

import jieba


_PUNCT_ONLY = re.compile(r"^\W+$", flags=re.UNICODE)

# 新增：用于字符 n-gram 的清洗（保留中文/字母/数字）
_KEEP_CHAR = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")

# 新增：1-gram hit 时忽略的字符
_CHAR_1GRAM_IGNORE = {"的"}


def normalize_text(s: str) -> str:
    if s is None:
        return ""
    return str(s).strip()


def normalize_for_char_ngram(s: str) -> str:
    """
    只保留中文/字母/数字，去掉空白和标点，便于做“连续字符匹配”。
    """
    s = normalize_text(s)
    if not s:
        return ""
    parts = _KEEP_CHAR.findall(s)
    return "".join(parts).lower()


def jieba_tokens(s: str) -> List[str]:
    s = normalize_text(s)
    if not s:
        return []
    toks = []
    for t in jieba.cut(s, cut_all=False):
        t = t.strip()
        if not t:
            continue
        # 丢掉纯标点/符号 token（避免“（ ） -”这类造成误判）
        if _PUNCT_ONLY.match(t):
            continue
        toks.append(t.lower())
    return toks


def acc_token_overlap(gt: str, out: str) -> bool:
    gt_set = set(jieba_tokens(gt))
    out_set = set(jieba_tokens(out))
    return len(gt_set & out_set) > 0


def acc_contains(gt: str, out: str) -> bool:
    gt = normalize_text(gt)
    out = normalize_text(out)
    if not gt or not out:
        return False
    return gt in out


def acc_char_1gram_hit(gt: str, out: str) -> bool:
    """
    指标4：存在 1 个字符匹配算正确（1-gram hit）
    但字符“的”不算匹配。
    """
    gt1 = normalize_for_char_ngram(gt)
    out1 = normalize_for_char_ngram(out)
    if not gt1 or not out1:
        return False

    for ch in gt1:
        if ch in _CHAR_1GRAM_IGNORE:
            continue
        if ch in out1:
            return True
    return False


def acc_char_2gram_hit(gt: str, out: str) -> bool:
    """
    指标3：存在2个及以上连续字符匹配算正确（用 2-gram hit 实现）
    """
    gt2 = normalize_for_char_ngram(gt)
    out2 = normalize_for_char_ngram(out)
    if len(gt2) < 2 or len(out2) < 2:
        return False

    # 只要任意一个 GT 的 2-gram 出现在 output 中就算对
    for i in range(len(gt2) - 1):
        if gt2[i : i + 2] in out2:
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_json", type=str, required=True, help="预测结果json（list[{image,groundtruth,output}]）")
    parser.add_argument("--show_misses", type=int, default=0, help="打印前N个错误样本")
    args = parser.parse_args()

    with open(args.pred_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    n = 0
    ok1 = 0
    ok2 = 0
    ok3 = 0
    ok4 = 0

    misses_1 = []
    misses_2 = []
    misses_3 = []
    misses_4 = []

    for ex in data:
        gt = ex.get("groundtruth", "")
        out = ex.get("output", "")
        img = ex.get("image", "")

        n += 1
        r1 = acc_token_overlap(gt, out)
        r2 = acc_contains(gt, out)
        r3 = acc_char_2gram_hit(gt, out)
        r4 = acc_char_1gram_hit(gt, out)

        ok1 += int(r1)
        ok2 += int(r2)
        ok3 += int(r3)
        ok4 += int(r4)

        if not r1:
            misses_1.append((img, gt, out))
        if not r2:
            misses_2.append((img, gt, out))
        if not r3:
            misses_3.append((img, gt, out))
        if not r4:
            misses_4.append((img, gt, out))

    print(f"count: {n}")
    print(f"accuracy_1(token_overlap>=1): {ok1/n:.4f} ({ok1}/{n})")
    print(f"accuracy_2(output_contains_gt): {ok2/n:.4f} ({ok2}/{n})")
    print(f"accuracy_3(char_2gram_hit): {ok3/n:.4f} ({ok3}/{n})")
    print(f"accuracy_4(char_1gram_hit, ignore='的'): {ok4/n:.4f} ({ok4}/{n})")

    if args.show_misses > 0:
        k = min(args.show_misses, len(misses_1))
        print(f"\n=== token_overlap 错误样本（前{k}条） ===")
        for i in range(k):
            img, gt, out = misses_1[i]
            print(f"\n[{i}] image={img}")
            print(f"GT : {gt}")
            print(f"OUT: {out}")

        k = min(args.show_misses, len(misses_2))
        print(f"\n=== contains 错误样本（前{k}条） ===")
        for i in range(k):
            img, gt, out = misses_2[i]
            print(f"\n[{i}] image={img}")
            print(f"GT : {gt}")
            print(f"OUT: {out}")

        k = min(args.show_misses, len(misses_3))
        print(f"\n=== 2-gram hit 错误样本（前{k}条） ===")
        for i in range(k):
            img, gt, out = misses_3[i]
            print(f"\n[{i}] image={img}")
            print(f"GT : {gt}")
            print(f"OUT: {out}")

        k = min(args.show_misses, len(misses_4))
        print(f"\n=== 1-gram hit(忽略'的') 错误样本（前{k}条） ===")
        for i in range(k):
            img, gt, out = misses_4[i]
            print(f"\n[{i}] image={img}")
            print(f"GT : {gt}")
            print(f"OUT: {out}")


if __name__ == "__main__":
    main()