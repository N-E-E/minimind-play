# python train_pretrain_vlm.py \
#     --epochs 4 \
#     --from_weight llm \

CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 train_sft_vlm.py \
    --epochs 2 \
    --from_weight pretrain_vlm \
    --device cuda \
    --batch_size 64 \
    --learning_rate 1e-5 \
