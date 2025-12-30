import json
import os
import random
from PIL import Image
from torch.utils.data import Dataset
import torch
from model.model_vlm import MiniMindVLM

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class VLMDataset(Dataset):
    def __init__(
        self,
        jsonl_path,
        images_path,
        tokenizer,
        preprocess=None,
        max_length=512,
        image_special_token='@' * 64,
        split: str = "train",          # "train" or "val"
        val_ratio: float = 0.05,       # 5%
        split_seed: int = 42,          # deterministic split
        return_meta: bool = False      # eval时返回原始信息
    ):
        super().__init__()
        self.samples = self.load_data(jsonl_path)
        self.images_path = images_path

        self.tokenizer = tokenizer
        self.max_length = max_length
        self.preprocess = preprocess
        self.image_token = image_special_token
        self.return_meta = return_meta

        self.bos_id = tokenizer('<|im_start|>assistant', add_special_tokens=False).input_ids
        self.eos_id = tokenizer('<|im_end|>', add_special_tokens=False).input_ids

        # -------- split: train/val --------
        assert split in ("train", "val"), f"split must be 'train' or 'val', got {split}"
        n = len(self.samples)
        idxs = list(range(n))
        rng = random.Random(split_seed)
        rng.shuffle(idxs)

        val_n = int(n * val_ratio)
        val_idxs = set(idxs[:val_n])  # 前val_n作为验证集（固定seed即可稳定）
        if split == "val":
            self._indices = [i for i in range(n) if i in val_idxs]
        else:
            self._indices = [i for i in range(n) if i not in val_idxs]
        # ---------------------------------

    def __len__(self):
        return len(self._indices)

    def load_data(self, path):
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                samples.append(data)
        return samples

    def _create_chat_prompt(self, conversations, add_generation_prompt: bool = False):
        messages = []
        for i, turn in enumerate(conversations):
            role = 'user' if i % 2 == 0 else 'assistant'
            messages.append({"role": role, "content": turn['content'].replace('<image>', self.image_token)})
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt
        )

    def _generate_loss_mask(self, input_ids):
        loss_mask = [0] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                # 保持你原逻辑不动（只做split/eval所需改动）
                for j in range(start + 1, min(end + len(self.eos_id) + 1, self.max_length)):
                    loss_mask[j] = 1
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return loss_mask

    def __getitem__(self, index: int):
        real_idx = self._indices[index]
        sample = self.samples[real_idx]

        image_paths = sample['image']
        prompt = self._create_chat_prompt(sample['conversations'], add_generation_prompt=False)

        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        loss_mask = self._generate_loss_mask(input_ids)

        X = torch.tensor(input_ids[:-1], dtype=torch.long)
        Y = torch.tensor(input_ids[1:], dtype=torch.long)
        loss_mask = torch.tensor(loss_mask[1:], dtype=torch.long)

        image_tensors = []
        for image_name in image_paths.split(','):
            image_name = image_name.strip()
            image = Image.open(f'{self.images_path}/{image_name}')
            image_tensor = MiniMindVLM.image2tensor(image, self.preprocess)
            image_tensors.append(image_tensor)
        image_tensors = torch.stack(image_tensors, dim=0)  # [num, 3, H, W]

        if self.return_meta:
            # 约定：conversations[0] 是 user，conversations[1] 是 assistant
            meta = {
                "image": image_paths,
                "question": sample["conversations"][0]["content"],
                "groundtruth": sample["conversations"][1]["content"],
            }
            return X, Y, loss_mask, image_tensors, meta

        return X, Y, loss_mask, image_tensors
