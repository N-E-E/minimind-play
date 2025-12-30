import os
import io
import json
import base64
import argparse

import pyarrow.parquet as pq
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=str, required=True, help="输入 parquet 路径")
    parser.add_argument("--out_jsonl", type=str, required=True, help="输出 jsonl 路径")
    parser.add_argument("--out_image_dir", type=str, required=True, help="输出图片目录")
    # parser.add_argument("--use_final", action="store_true", help="使用 final_question/final_answer（默认使用 recognition_*）")

    # 新增：分辨率过滤范围与缩放倍数
    parser.add_argument("--min_hw", type=int, default=3000, help="最小宽高（含）")
    parser.add_argument("--max_hw", type=int, default=6000, help="最大宽高（含）")
    parser.add_argument("--downscale", type=int, default=8, help="缩小倍数（宽高各除以该值）")

    args = parser.parse_args()

    os.makedirs(args.out_image_dir, exist_ok=True)

    t = pq.read_table(args.parquet)

    # if args.use_final:
    #     q_col, a_col = "final_question", "final_answer"
    # else:
    q_col, a_col = "recognition_question", "recognition_answer"

    required = {q_col, a_col, "image_base64"}
    missing = [c for c in required if c not in t.column_names]
    if missing:
        raise ValueError(f"Missing columns in parquet: {missing}. Available: {t.column_names}")

    n = len(t)
    kept = 0
    skipped_decode = 0
    skipped_size = 0

    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for i in range(n):
            q = t[q_col][i].as_py()
            a = t[a_col][i].as_py()
            b64_str = t["image_base64"][i].as_py()

            # 解码并读取尺寸
            try:
                img_bytes = base64.b64decode(b64_str)
                img = Image.open(io.BytesIO(img_bytes))
                w, h = img.size
            except Exception:
                skipped_decode += 1
                continue

            # 过滤：宽高都在 [min_hw, max_hw]
            if not (args.min_hw <= w <= args.max_hw and args.min_hw <= h <= args.max_hw):
                skipped_size += 1
                continue

            # 10倍缩小（宽高各除以 downscale）
            new_w = max(1, w // args.downscale)
            new_h = max(1, h // args.downscale)
            img = img.convert("RGB").resize((new_w, new_h), resample=Image.Resampling.LANCZOS)

            # 保存图片（连续编号）
            img_name = f"simplevqa_{kept:08d}.jpg"
            img_path = os.path.join(args.out_image_dir, img_name)
            img.save(img_path, format="JPEG", quality=95)

            record = {
                "conversations": [
                    {"role": "user", "content": f"{q}<image>"},
                    {"role": "assistant", "content": a},
                ],
                "image": img_name,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1

            if kept % 200 == 0:
                print(f"kept {kept} samples...")

    print(
        "Done.\n"
        f"- total:   {n}\n"
        f"- kept:    {kept}\n"
        f"- skipped (decode): {skipped_decode}\n"
        f"- skipped (size):   {skipped_size}\n"
        f"- filter: width/height in [{args.min_hw}, {args.max_hw}], downscale={args.downscale}x"
    )


if __name__ == "__main__":
    main()
    
    
# python convert_chinese_vqa.py \
#   --parquet chinese_simplevqa.parquet \
#   --out_jsonl simplevqa_filtered.jsonl \
#   --out_image_dir simplevqa_images_filtered \
#   --downscale 8 \
#   --min_hw 3000 \
#   --max_hw 6000