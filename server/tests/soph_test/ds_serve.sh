#!/usr/bin/env bash
INPUT_LENGTH=600
MAX_NEW_TOKENS=1024
BATCH=128
MODEL=/data/model/DeepSeek-V3

echo "====================================================================="
# 计算 KVCACHE_BLOCKS
# 1) 单序列 block 数：对 (input + output + 128) 做 16 对齐
SINGLE_BLOCKS=$(( (INPUT_LENGTH + MAX_NEW_TOKENS + 128 + 15) / 16 ))
# 2) 乘上 batch
KVCACHE_BLOCKS=$(( SINGLE_BLOCKS * BATCH ))

# 定义基础token限制
SINGLE_SEQ_TOKENS=$((INPUT_LENGTH + MAX_NEW_TOKENS + 128))
MAX_BATCH_TOTAL_TOKENS=$((BATCH * SINGLE_SEQ_TOKENS))
MAX_BATCH_PREFILL_TOKENS=$((BATCH * INPUT_LENGTH + 128 * BATCH))

# 单芯模拟8芯起服务
# TP=1

# CHIP_MAP=14 \
# SIMULATE_RANK_NUM=8 \
# I_WANNA_SEE_ALL_THE_KERNEL_LAUNCHES=1 \
# TPU_ALLOCATOR_FREE_DELAY_IN_MS=100 \
# DEFAULT_GENERATION_LENGTH=$MAX_NEW_TOKENS \
# PYTORCH_TPU_ALLOCATOR=caching \
# TPU_GRAPHS=$BATCH \
# TPU_CACHE_TAG_REUSE=0 \
# KVCACHE_BLOCKS=$KVCACHE_BLOCKS \
# text-generation-launcher \
#     --model-id $MODEL \
#     --num-shard $TP \
#     --max-batch-size $BATCH \
#     --waiting-served-ratio $BATCH \
#     --max-batch-total-tokens $MAX_BATCH_TOTAL_TOKENS \
#     --max-waiting-tokens $MAX_BATCH_TOTAL_TOKENS \
#     --max-batch-prefill-tokens $MAX_BATCH_PREFILL_TOKENS \
#     --max-total-tokens $SINGLE_SEQ_TOKENS \
#     --max-input-tokens $((INPUT_LENGTH + 128))
#      --speculate 2

# 8芯起服务
TP=8

TPU_ALLOCATOR_ALIGN_SIZE=4096 \
TPU_ALLOCATOR_FREE_DELAY_IN_MS=100 \
DEFAULT_GENERATION_LENGTH=$MAX_NEW_TOKENS \
PYTORCH_TPU_ALLOCATOR=caching \
TPU_GRAPHS=$BATCH \
TPU_CACHE_TAG_REUSE=0 \
KVCACHE_BLOCKS=$KVCACHE_BLOCKS \
text-generation-launcher \
    --model-id $MODEL \
    --num-shard $TP \
    --max-batch-size $BATCH \
    --waiting-served-ratio $BATCH \
    --max-batch-total-tokens $MAX_BATCH_TOTAL_TOKENS \
    --max-waiting-tokens $MAX_BATCH_TOTAL_TOKENS \
    --max-batch-prefill-tokens $MAX_BATCH_PREFILL_TOKENS \
    --max-total-tokens $SINGLE_SEQ_TOKENS \
    --max-input-tokens $((INPUT_LENGTH + 128))

# 压测请求参数
#  timeout 24h python tests/soph_test/test_api_stress.py     --model-id /data/model/DeepSeek-V3     --max-batch-total-tokens 278528     --max-batch-prefill-tokens 147456     --max-total-tokens  1024    --max-input-tokens 600     --max-batch-size 128 --loop 1000