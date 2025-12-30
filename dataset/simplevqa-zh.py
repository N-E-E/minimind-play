import pandas as pd
import json
import torch
import io
from PIL import Image
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
import base64
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei']


if __name__ == '__main__':
    for path in ['chinese_simplevqa.parquet']:
        t = pq.read_table(path)
        print(t[:5])

        print("\n=== 前5条：recognition_question / recognition_answer / image_size ===")
        for i in range(min(5, len(t))):
            q = t["recognition_question"][i].as_py()
            a = t["recognition_answer"][i].as_py()

            # image_base64 是 base64 字符串（通常是 jpg bytes 的 base64 编码）
            b64_str = t["image_base64"][i].as_py()
            img_bytes = base64.b64decode(b64_str)
            img = Image.open(io.BytesIO(img_bytes))

            print(f"\n[{i}]")
            print(f"Q: {q}")
            print(f"A: {a}")
            print(f"Image size (W,H): {img.size}, mode={img.mode}")

        # ====== 统计全数据集分辨率 ======
        min_w = 10**18
        max_w = 0
        min_h = 10**18
        max_h = 0
        sum_w = 0
        sum_h = 0
        sum_pixels = 0
        n = len(t)
        print(f"\n=== 统计数据集 {path} 中所有 {n} 张图像的分辨率 ===")

        for i in range(n):
            b64_str = t["image_base64"][i].as_py()
            img_bytes = base64.b64decode(b64_str)
            img = Image.open(io.BytesIO(img_bytes))
            w, h = img.size

            if w < min_w: min_w = w
            if w > max_w: max_w = w
            if h < min_h: min_h = h
            if h > max_h: max_h = h

            sum_w += w
            sum_h += h
            sum_pixels += w * h

            if (i + 1) % 100 == 0:
                print(f"processed {i+1}/{n}...")

        avg_w = sum_w / n
        avg_h = sum_h / n
        avg_pixels = sum_pixels / n

        print("\n=== Dataset image resolution stats ===")
        print(f"count: {n}")
        print(f"width : min={min_w}, max={max_w}, avg={avg_w:.2f}")
        print(f"height: min={min_h}, max={max_h}, avg={avg_h:.2f}")
        print(f"avg pixels: {avg_pixels:.0f}")
        print(f"avg resolution (approx): {avg_w:.0f} x {avg_h:.0f}")

