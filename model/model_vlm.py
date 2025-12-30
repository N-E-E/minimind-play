import os

import torch
import warnings
from .model_minimind import *
from typing import Optional, Tuple, List
from torch import nn
from transformers import CLIPProcessor, CLIPModel
from typing import List

warnings.filterwarnings('ignore')


class VLMConfig(MiniMindConfig):
    model_type = "minimind-v"

    def __init__(
            self,
            placeholder_len = 64,
            image_special_token: str = '@',
            image_ids: List = [34],
            # image_special_token: str = '@' * 196,
            # image_ids: List = [34] * 196,
            **kwargs,
    ):
        self.image_special_token = image_special_token * placeholder_len
        self.image_ids = image_ids * placeholder_len
        super().__init__(**kwargs)
        
    
class LearnableQueryResampler(nn.Module):
    def __init__(self, ve_hidden_size=768, hidden_size=512, num_queries=64, num_heads=8, ffn_mult=4):
        super().__init__()
        self.num_queries = num_queries
        self.hidden_size = hidden_size

        # learnable queries: (Q, D)
        self.query = nn.Parameter(torch.randn(num_queries, hidden_size) * 0.02)

        # project vision tokens -> hidden_size for K/V
        self.kv_proj = nn.Linear(ve_hidden_size, hidden_size)

        self.ln_q = nn.LayerNorm(hidden_size)
        self.ln_kv = nn.LayerNorm(hidden_size)

        self.attn = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=num_heads, batch_first=True)

        # simple FFN block
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, ffn_mult * hidden_size),
            nn.GELU(),
            nn.Linear(ffn_mult * hidden_size, hidden_size),
        )
        
        self.register_buffer(
            "vision_pos_2d",
            self.__class__.build_2d_positions(14, 14),
            persistent=False
        )
        
        half_dim = hidden_size // 2
        cos_x, sin_x = self.__class__.build_rope_cache(half_dim, max_pos=14)
        cos_y, sin_y = self.__class__.build_rope_cache(half_dim, max_pos=14)
        self.register_buffer("rope_cos_x", cos_x, persistent=False)
        self.register_buffer("rope_sin_x", sin_x, persistent=False)
        self.register_buffer("rope_cos_y", cos_y, persistent=False)
        self.register_buffer("rope_sin_y", sin_y, persistent=False)

        
    @staticmethod
    def build_2d_positions(h=14, w=14):
        ys, xs = torch.meshgrid(
            torch.arange(h),
            torch.arange(w),
            indexing="ij"
        )
        return torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)  # [196, 2]
        
    @staticmethod
    def build_rope_cache(dim, max_pos=32):
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        pos = torch.arange(max_pos).float()
        freqs = torch.einsum("i,j->ij", pos, inv_freq)
        return torch.cos(freqs), torch.sin(freqs)
    
    @staticmethod
    def apply_rope(x, cos, sin):
        # x: [B, T, D]
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        return torch.cat([x1 * cos - x2 * sin,
                        x1 * sin + x2 * cos], dim=-1)

    @staticmethod
    def apply_2d_rope(x, pos_2d, cos_x, sin_x, cos_y, sin_y):
        """
        x: [B, 196, 512]
        pos_2d: [196, 2]  (x, y)
        """
        # --- dtype/device align (important for fp16/bf16) ---
        pos_2d = pos_2d.to(device=x.device)
        cos_x = cos_x.to(device=x.device, dtype=x.dtype)
        sin_x = sin_x.to(device=x.device, dtype=x.dtype)
        cos_y = cos_y.to(device=x.device, dtype=x.dtype)
        sin_y = sin_y.to(device=x.device, dtype=x.dtype)
        # ----------------------------------------------------

        D = x.size(-1)
        x_x, x_y = x[..., :D // 2], x[..., D // 2:]

        px = pos_2d[:, 0].long()
        py = pos_2d[:, 1].long()

        x_x = LearnableQueryResampler.apply_rope(x_x, cos_x[px], sin_x[px])
        x_y = LearnableQueryResampler.apply_rope(x_y, cos_y[py], sin_y[py])

        return torch.cat([x_x, x_y], dim=-1)

    def forward(self, vision_tokens: torch.Tensor):
        """
        vision_tokens:
          - [B, 196, 768]  (single image)
          - or [B, N, 196, 768] (multi-image)
        return:
          - [B, 64, 512] or [B, N, 64, 512]
        """
        if vision_tokens.dim() == 4:
            B, N, T, C = vision_tokens.shape
            x = vision_tokens.view(B * N, T, C)
            out = self._forward_3d(x)  # [B*N, 64, 512]
            return out.view(B, N, self.num_queries, self.hidden_size)

        return self._forward_3d(vision_tokens)

    def _forward_3d(self, x: torch.Tensor):
        # x: [B, 196, 768]
        kv = self.kv_proj(x)               # [B, 196, 512]
        kv = self.ln_kv(kv)
        kv = self.__class__.apply_2d_rope(
            kv,
            self.vision_pos_2d,  # 不必在这里 .to(device)，apply_2d_rope 内部会统一处理
            self.rope_cos_x, self.rope_sin_x,
            self.rope_cos_y, self.rope_sin_y
        )

        B = kv.size(0)
        q = self.query.unsqueeze(0).expand(B, -1, -1)  # [B, 64, 512]
        q = self.ln_q(q)

        attn_out, _ = self.attn(query=q, key=kv, value=kv, need_weights=False)  # [B, 64, 512]
        z = attn_out + q
        z = z + self.ffn(z)
        return z



class VisionProj(nn.Module):
    def __init__(self, ve_hidden_size=768, hidden_size=512):
        super().__init__()
        self.ve_hidden_size = ve_hidden_size
        self.hidden_size = hidden_size
        self.vision_proj = nn.Sequential(
            nn.Linear(self.ve_hidden_size, self.hidden_size)
        )

    def forward(self, image_encoders):
        vision_proj = self.vision_proj(image_encoders)
        return vision_proj


# 继承自语言模型
class MiniMindVLM(MiniMindForCausalLM):
    config_class = VLMConfig

    def __init__(self, params: VLMConfig = None, vision_model_path="./model/vision_model/clip-vit-base-patch16"):
        super().__init__(params)
        if not params: params = VLMConfig()
        self.params = params
        self.vision_encoder, self.processor = self.__class__.get_vision_model(vision_model_path)
        self.vision_proj = VisionProj(hidden_size=params.hidden_size)
        
        self.vision_resampler = LearnableQueryResampler(
            ve_hidden_size=768,
            hidden_size=params.hidden_size,
            num_queries=64,
            num_heads=8,
        )


    @staticmethod
    def get_vision_model(model_path: str):
        from transformers import logging as hf_logging
        hf_logging.set_verbosity_error()
        if not os.path.exists(model_path):
            return None, None
        model = CLIPModel.from_pretrained(model_path)
        processor = CLIPProcessor.from_pretrained(model_path)
        # 冻结 vision_encoder 的所有参数
        for param in model.parameters():
            param.requires_grad = False
        return model.eval(), processor

    @staticmethod
    def image2tensor(image, processor):
        if image.mode in ['RGBA', 'LA']: image = image.convert('RGB')
        inputs = processor(images=image, return_tensors="pt")['pixel_values']
        return inputs

    @staticmethod
    def get_image_embeddings(image_tensors, vision_model):
        with torch.no_grad():
            outputs = vision_model.vision_model(pixel_values=image_tensors)
        img_embedding = outputs.last_hidden_state[:, 1:, :].squeeze()
        return img_embedding

    def count_vision_proj(self, tokens, h, vision_tensors=None, seqlen=512):
        def find_indices(tokens, image_ids):
            image_ids_tensor = torch.tensor(image_ids).to(tokens.device)
            len_image_ids = len(image_ids)
            if len_image_ids > tokens.size(1):
                return None
            tokens_view = tokens.unfold(1, len_image_ids, 1)
            matches = (tokens_view == image_ids_tensor).all(dim=2)
            return {
                batch_idx: [(idx.item(), idx.item() + len_image_ids - 1) for idx in
                            matches[batch_idx].nonzero(as_tuple=True)[0]]
                for batch_idx in range(tokens.size(0)) if matches[batch_idx].any()
            } or None

        image_indices = find_indices(tokens, self.params.image_ids)
        if vision_tensors is not None and image_indices:
            # vision_proj = self.vision_proj(vision_tensors)  # output last dim = 512
            vision_proj = vision_tensors  # 已经是 [B, num, 64, 512] 的 resampler 输出
            
            if len(vision_proj.shape) == 3:
                vision_proj = vision_proj.unsqueeze(0)
            new_h = []
            for i in range(h.size(0)):
                if i in image_indices:
                    h_i = h[i]
                    img_idx = 0
                    for start_idx, end_idx in image_indices[i]:
                        if img_idx < vision_proj.size(1):
                            h_i = torch.cat((h_i[:start_idx], vision_proj[i][img_idx], h_i[end_idx + 1:]), dim=0)[
                                  :seqlen]
                            img_idx += 1
                    new_h.append(h_i)
                else:
                    new_h.append(h[i])
            return torch.stack(new_h, dim=0)
        return h

    def forward(self,
                input_ids: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
                use_cache: bool = False,
                logits_to_keep: Union[int, torch.Tensor] = 0,
                pixel_values: Optional[torch.FloatTensor] = None,
                **args):
        batch_size, seq_length = input_ids.shape  # [16, 639]
        if hasattr(past_key_values, 'layers'): past_key_values = None
        past_key_values = past_key_values or [None] * len(self.model.layers)
        # print(past_key_values)
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        # print(f'start_pos: {start_pos}')  # start_pos: 0

        hidden_states = self.model.dropout(self.model.embed_tokens(input_ids))
        # print(f'Initial hidden_states.shape: {hidden_states.shape}')  # [16, 639, 512]

        if pixel_values is not None and start_pos == 0:
            if len(pixel_values.shape) == 6:  # [16, 1, 1, 3, 224, 224]
                pixel_values = pixel_values.squeeze(2)
            bs, num, c, im_h, im_w = pixel_values.shape
            stack_dim = 1 if bs > 1 else 0
            vision_tensors = torch.stack([
                MiniMindVLM.get_image_embeddings(pixel_values[:, i, :, :, :], self.vision_encoder)
                for i in range(num)
            ], dim=stack_dim)
            # print(f'vision_tensors.shape: {vision_tensors.shape}')  # [16, 1, 196, 768]
            
            vision_tensors = self.vision_resampler(vision_tensors)
            # print(f'After resampler vision_tensors.shape: {vision_tensors.shape}')  # [16, 1, 64, 512]
            
            hidden_states = self.count_vision_proj(tokens=input_ids, h=hidden_states, vision_tensors=vision_tensors,
                                                   seqlen=input_ids.shape[1])
            # print(f'After vision_proj hidden_states.shape: {hidden_states.shape}')  # [16, 639, 512]
            # exit(0)
            
        position_embeddings = (
            self.model.freqs_cos[start_pos:start_pos + seq_length],
            self.model.freqs_sin[start_pos:start_pos + seq_length]
        )

        presents = []
        for layer_idx, (layer, past_key_value) in enumerate(zip(self.model.layers, past_key_values)):
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            presents.append(present)

        hidden_states = self.model.norm(hidden_states)

        aux_loss = sum(
            layer.mlp.aux_loss
            for layer in self.model.layers
            if isinstance(layer.mlp, MOEFeedForward)
        )
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        # print(f'slice_indices: {slice_indices}')  # slice_indices: slice(0, None, None)
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        # print(f'logits.shape: {logits.shape}')  # [16, 639, vocab_size]
        output = CausalLMOutputWithPast(logits=logits, past_key_values=presents, hidden_states=hidden_states)
        # print(f'output: {output}')
        output.aux_loss = aux_loss
        return output
