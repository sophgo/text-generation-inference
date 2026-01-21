from typing import Iterable, Optional, Set, Tuple

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from text_generation_server.layers import (
    TensorParallelColumnLinear,
    TensorParallelEmbedding,
    tensor_parallel,
    FastLinear,
    attention
)
from text_generation_server.layers.attention.kv_cache import KVCache
TensorParallelHead = tensor_parallel.TensorParallelHead
Seqlen = attention.Seqlen
from text_generation_server.layers.rotary import PositionRotaryEmbedding
from text_generation_server.utils.import_utils import SYSTEM
from text_generation_server.utils.weights import Weights
from text_generation_server.utils.speculate import get_speculate
import soph_config
from loguru import logger
class DeepSeekLayerForwardParam:
    def __init__(self, residual, cos, sin, cu_seqlen_prefill, block_tables, slots, input_lengths, cache_lengths, kvu, max_s, mask,
                 attn_buffer, rms_buffer, mlp_buffer, gathered_experts_out_buf,
                 shared_expert_out_buf, default_device, default_dtype):
        self.residual = residual
        self.cos = cos
        self.sin = sin
        self.cu_seqlen_prefill = cu_seqlen_prefill
        self.block_tables = block_tables
        self.slots = slots
        self.input_lengths = input_lengths
        self.cache_lengths = cache_lengths
        self.kvu = kvu
        self.max_s = max_s
        self.mask = mask
        self.attn_buffer = attn_buffer
        self.rms_buffer = rms_buffer
        self.mlp_buffer = mlp_buffer
        self.gathered_experts_out_buf = gathered_experts_out_buf
        self.shared_expert_out_buf = shared_expert_out_buf
        self.default_device = default_device
        self.default_dtype = default_dtype
class SophTensorEmbedding(nn.Module):
    def __init__(self, prefix: str, weights):
        super().__init__()
        self.weight = weights.get_tensor(f"{prefix}.weight", to_device= True)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        out = torch.nn.functional.embedding(input, self.weight)
        return out
class SophRMSNorm(nn.Module):
    def __init__(self, prefix, weights, eps=1e-6):
        super().__init__()
        weight = weights.get_tensor(f"{prefix}.weight", to_device= True)
        self.weight = nn.Parameter(weight)
        self.variance_epsilon = eps

    def forward(self, output, hidden_states, residual=None):
        if residual is not None:
            hidden_states += residual
        residual = hidden_states
        torch.ops.my_ops.rmsnorm_forward(
            hidden_states,
            self.weight,
            None,
            output,
            hidden_states.dim() - 1,
            self.variance_epsilon,
        )
        return residual

class SharedHead(nn.Module):
    def __init__(
        self,
        prefix: str,
        config: PretrainedConfig,
        weights: Weights = None,
    ) -> None:
        super().__init__()
        self.norm = SophRMSNorm(
            prefix=f"{prefix}.shared_head.norm", weights=weights, eps=config.rms_norm_eps
        )
        self.head = TensorParallelHead.load(
            config, prefix=f"{prefix}.shared_head.head", weights=weights
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        norm_out_buffer = torch.empty_like(hidden_states)
        self.norm(norm_out_buffer, hidden_states)
        return norm_out_buffer


class DeepSeekMultiTokenPredictorLayer(nn.Module):
    def __init__(
        self,
        prefix: str,
        config: PretrainedConfig,
        weights: Weights,
        mtp_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embed_tokens = SophTensorEmbedding(
            prefix=f"{prefix}.embed_tokens", weights=weights
        )
        self.enorm = SophRMSNorm(prefix=f"{prefix}.enorm", weights=weights, eps=config.rms_norm_eps)
        self.hnorm = SophRMSNorm(prefix=f"{prefix}.hnorm", weights=weights, eps=config.rms_norm_eps)
        self.eh_proj = FastLinear.load(
            config,
            prefix=f"{prefix}.eh_proj",
            weights=weights,
            bias=False,
        )
        # self.eh_proj.weight.data = self.eh_proj.weight.data.T
        self.shared_head = SharedHead(prefix, config=config, weights=weights)
        from text_generation_server.models.custom_modeling.soph_deepseek_v3_modeling import DeepseekV3Layer
        self.deepseekv3_layer = DeepseekV3Layer(
            # prefix=f"{prefix}.deepseekv3_layer", layer_id=0, config=config, weights=weights
            prefix="model", layer_id=mtp_idx, config=config, weights=weights
        )
        self.deepseekv3_layer.self_attn.is_MTP = True
        self.max_seq_len = 0
        self.normed_cat_buffer = None
        self.hidden_states_buffer = None
    def update_buffer(self, previous_hidden_states, device):
        seqlen = previous_hidden_states.shape[0]
        if seqlen < self.max_seq_len:
            return
        else:
            self.max_seq_len = seqlen
            opts = dict(device=device, dtype=torch.bfloat16)
            self.normed_cat_buffer = torch.empty(self.max_seq_len, 2*previous_hidden_states.shape[1], **opts)
            self.hidden_states_buffer = torch.empty_like(previous_hidden_states, **opts)
    def forward(
        self,
        input_ids: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        spec_i: int,
        kv_cache: KVCache,
        lm_head_indices: Optional[torch.Tensor],
        params: DeepSeekLayerForwardParam,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of the Multi-Token Predictor Layer."""
        inputs_embeds = self.embed_tokens(input_ids)
        seqlen = previous_hidden_states.shape[0]
        is_graph_mode = params.input_lengths.device.type != 'cpu'
        self.update_buffer(previous_hidden_states, previous_hidden_states.device)
        normed_cat_buffer = self.normed_cat_buffer[:seqlen]
        hidden_states = self.hidden_states_buffer[:seqlen]

        self.enorm(params.rms_buffer, inputs_embeds)
        self.hnorm(params.mlp_buffer, previous_hidden_states)
        torch.cat([params.rms_buffer, params.mlp_buffer], dim=-1, out=normed_cat_buffer)
        torch.matmul(normed_cat_buffer, self.eh_proj.weight.T, out=hidden_states)

        hidden_states, residual = self.deepseekv3_layer(
            hidden_states,
            params.residual,
            params.cos,
            params.sin,
            params.cu_seqlen_prefill,
            kv_cache,
            params.block_tables,
            params.slots,
            params.input_lengths,
            params.cache_lengths,
            params.kvu,
            params.max_s,
            params.mask,
            params.attn_buffer,
            params.rms_buffer,
            params.mlp_buffer,
            params.gathered_experts_out_buf,
            params.shared_expert_out_buf,
            is_graph_mode,
            params.default_device,
            params.default_dtype,
            mtp_i=spec_i,
        )
        torch.add(hidden_states, residual, out=hidden_states)
        residual = self.shared_head.norm(params.rms_buffer, hidden_states)
        lm_head_input = params.rms_buffer[lm_head_indices] if lm_head_indices is not None else params.rms_buffer
        spec_logits = self.shared_head.head(lm_head_input)
        return hidden_states, spec_logits


class DeepSeekMultiTokenPredictor(nn.Module):
    def __init__(self, config: PretrainedConfig, prefix: str, weights: Weights):
        super().__init__()
        if soph_config.DEBUG_MODE:
            self.mtp_start_layer_idx = 61 # hardcoded for debug mode cuz num_hidden_layers could be modified
        else:
            self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = config.num_nextn_predict_layers # for deepseek_v3, self.num_mtp_layers = 1
        self.n_predict = get_speculate()
        self.layers = torch.nn.ModuleList([
            DeepSeekMultiTokenPredictorLayer(
                f"{prefix}.layers.{self.mtp_start_layer_idx + i}",
                config,
                weights,
                self.mtp_start_layer_idx,
            )
            for i in range(self.num_mtp_layers)
        ])
        self.head_size = self.layers[0].deepseekv3_layer.self_attn.head_size
        self.value_head_size = self.layers[0].deepseekv3_layer.self_attn.value_head_size
        self.num_heads = self.layers[0].deepseekv3_layer.self_attn.num_heads
        self.num_key_value_heads = self.layers[0].deepseekv3_layer.self_attn.num_key_value_heads
        self.num_experts_per_tok = config.num_experts_per_tok
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.rotary_emb = PositionRotaryEmbedding.static(
            config=config,
            dim=self.qk_rope_head_dim,
            base=config.rope_theta,
            device=weights.device,
        )
        self.mlp_buffer  = None
        self.attn_buffer = None
        self.rms_buffer  = None
        self.speculative_logits = None
        self.vocab_size = config.vocab_size
        self.max_seq_len = 0

    def assign_buffer(self, previous_hidden_states):
        seqlen = previous_hidden_states.shape[0]
        self.attn_buffer = {}
        self.attn_buffer["attn_out"] = previous_hidden_states.new_empty((seqlen, self.num_heads, self.value_head_size))
        self.attn_buffer["o_proj_out"] = torch.empty_like(previous_hidden_states)
        self.attn_buffer["lquery"] = previous_hidden_states.new_empty((seqlen, self.q_lora_rank))
        self.attn_buffer["normed_lquery"] = previous_hidden_states.new_empty((seqlen, self.q_lora_rank))
        self.attn_buffer["lkv_nope"] = previous_hidden_states.new_empty((seqlen, self.kv_lora_rank))
        self.attn_buffer["normed_lkv_nope"] = previous_hidden_states.new_empty((seqlen, self.kv_lora_rank))
        self.attn_buffer["lkv"] = previous_hidden_states.new_empty((seqlen, self.kv_lora_rank + self.qk_rope_head_dim))
        self.attn_buffer["key_pe"] = previous_hidden_states.new_empty((seqlen, self.qk_rope_head_dim))
        self.rms_buffer = torch.empty_like(previous_hidden_states)
        self.mlp_buffer = torch.empty_like(previous_hidden_states)
        self.gathered_experts_out_buf = torch.empty(
            previous_hidden_states.size(0),
            self.num_experts_per_tok,
            previous_hidden_states.size(1),
            device=previous_hidden_states.device, dtype=previous_hidden_states.dtype)
        self.shared_expert_out_buf = torch.empty_like(previous_hidden_states)
        return (
            self.attn_buffer,
            self.rms_buffer,
            self.mlp_buffer,
            self.gathered_experts_out_buf,
            self.shared_expert_out_buf
        )

    def update_buffer(self, previous_hidden_states):
        seqlen = previous_hidden_states.shape[0]
        if seqlen > self.max_seq_len:
            self.max_seq_len = seqlen
            return self.assign_buffer(previous_hidden_states)
        else:
            attn_buffer = {
                key: self.attn_buffer[key][:seqlen]
                for key in self.attn_buffer
            }
            rms_buffer = self.rms_buffer[:seqlen]
            mlp_buffer = self.mlp_buffer[:seqlen]
            gathered_experts_out_buf = self.gathered_experts_out_buf[:seqlen]
            shared_expert_out_buf = self.shared_expert_out_buf[:seqlen]
            return (
                attn_buffer,
                rms_buffer,
                mlp_buffer,
                gathered_experts_out_buf,
                shared_expert_out_buf
            )

    def forward(
        self,
        previous_hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        accepted_ids: torch.Tensor,
        **speculator_params,
    ) -> torch.Tensor:
        kv_cache = speculator_params.get("kv_cache")
        block_tables = speculator_params.get("block_tables")
        slots = speculator_params.get("slots")
        seqlen = speculator_params.get("seqlen")
        input_lengths = seqlen.input_lengths if isinstance(seqlen, Seqlen) else seqlen
        cache_lengths = seqlen.cache_lengths if isinstance(seqlen, Seqlen) else seqlen
        max_s = speculator_params.get("max_s", 0)
        lm_head_indices = speculator_params.get("lm_head_indices")
        B = accepted_ids.shape[0]
        S = self.n_predict + 1
        cu_seqlen_prefill = speculator_params.get("cu_seqlen_prefill")
        is_prefill = cu_seqlen_prefill is not None
        default_device = previous_hidden_states.device
        default_dtype = previous_hidden_states.dtype

        # init or update logits buffer when batch size changes
        if self.speculative_logits is None or B > self.speculative_logits.shape[0]:
             self.speculative_logits = torch.empty(
                B,
                self.n_predict,
                self.vocab_size,
                device=previous_hidden_states.device,
                dtype=previous_hidden_states.dtype,
            )
        speculative_logits = self.speculative_logits[:B] #(B, S, vocab_size)

        for spec_i in range(self.n_predict):
            cos, sin = self.rotary_emb.get_cos_sin(
                positions, max_s, default_dtype
            )
            cos = cos.repeat(1, 1, 2).to(default_device)
            sin = sin.repeat(1, 1, 2).to(default_device)
            residual = None
            mask = None
            kvu = None
            if is_prefill and spec_i == 0:
                mask = torch.triu(torch.full((max_s, max_s), -65504.0, dtype=default_dtype), diagonal=1).to(default_device)
                kvu = torch.empty((max_s, self.num_heads, self.qk_nope_head_dim + self.value_head_size), dtype=default_dtype).to(default_device)

            # update buffers in MTP according to the shape of previous_hidden_states
            if self.mlp_buffer is None or previous_hidden_states.shape[0] != self.mlp_buffer.shape[0]:
                (
                    attn_buffer,
                    rms_buffer,
                    mlp_buffer,
                    gathered_experts_out_buf,
                    shared_expert_out_buf
                ) = self.update_buffer(previous_hidden_states)
            else:
                attn_buffer = self.attn_buffer
                rms_buffer = self.rms_buffer
                mlp_buffer = self.mlp_buffer
                gathered_experts_out_buf = self.gathered_experts_out_buf
                shared_expert_out_buf = self.shared_expert_out_buf

            params = DeepSeekLayerForwardParam(
                residual,
                cos,
                sin,
                cu_seqlen_prefill,
                block_tables,
                slots,
                input_lengths,
                cache_lengths,
                kvu,
                max_s,
                mask,
                attn_buffer,
                rms_buffer,
                mlp_buffer,
                gathered_experts_out_buf,
                shared_expert_out_buf,
                default_device,
                default_dtype)
            hidden_states, spec_logits = self.layers[spec_i % self.num_mtp_layers](
                input_ids,
                previous_hidden_states,
                spec_i,
                kv_cache[-1],
                lm_head_indices,
                params,
            )

            if spec_i == 0:
                # fill speculative logits MTP token 2 and after
                #in prefill stage, return valid logits of each batch using lm_head only
                if is_prefill:
                    assert lm_head_indices is not None # lm_head_indices are used to select valid logits and hidden_states in prefill stage
                    hidden_states = hidden_states[lm_head_indices]
                    speculative_logits[:, spec_i] = spec_logits[lm_head_indices].unsqueeze(0).exp()

                #in decode stage, return the last token logits in each batch
                else:
                    # spec_logits = [B*S, vocab_size] => [B， S, vocab_size]
                    # option1: construct mtp logits indices using list if accepted_ids.device is on CPU
                    mtp_indices =  [(i * S + accepted_num - 1) for i, accepted_num in enumerate(accepted_ids.tolist())]
                    hidden_states = hidden_states[mtp_indices]
                    # option2: construct mtp logits indices using tensor if accepted_ids.device is on TPU
                    """
                    batch_starts = torch.arange(0, B) * S
                    mtp_indices = batch_starts + accepted_ids - 1
                    """
                    speculative_logits[:, spec_i] = spec_logits[mtp_indices]
            else:
                speculative_logits[:, spec_i] = spec_logits

            """
            # update metadata for MTP token 2 and after
            # for input_length = 128, batch = 4, MTP token number = 3,
            # prefill stage:
                - main model:
                    input_lengths = [128, 128, 128, 128]
                    cache_lengths = [0, 0, 0, 0]
                - MTP1:
                    input_lengths = [128, 128, 128, 128]
                    cache_lengths = [0, 0, 0, 0]
                - MTP2:
                    input_lengths = [1, 1, 1, 1]
                    cache_lengths = [128, 128, 128, 128]
                - MTP3:
                    input_lengths = [1, 1, 1, 1]
                    cache_lengths = [129, 129, 129, 129]
                generate_token = 1
            # decode stage: (consider the case where accepted_ids = 1 for all batches)
                - main model:
                    input_lengths = [4, 4, 4, 4]
                    cache_lengths = [128, 128, 128, 128]
                    generate_token = 4
                - MTP1:
                    input_lengths = [4, 4, 4, 4]
                    cache_lengths = [128, 128, 128, 128]
                    generate_token = 4
                - MTP2:
                    input_lengths = [1, 1, 1, 1]
                    cache_lengths = [129, 129, 129, 129]
                    generate_token = 1
                - MTP3:
                    input_lengths = [1, 1, 1, 1]
                    cache_lengths = [130, 130, 130, 130]
                    generate_token = 1
            """
            if self.n_predict > 1:
                next_input_id = speculative_logits[:, spec_i].contiguous().argmax(dim=-1)
                input_ids = next_input_id
                previous_hidden_states = hidden_states

                if is_prefill and spec_i == 0:
                    cache_lengths = input_lengths + spec_i
                else:
                    cache_lengths = cache_lengths + 1
                input_lengths = torch.ones_like(input_lengths)
                positions = positions + 1
                if is_prefill:
                    # Subsequent MTP tokens in prefill are treated as decode
                    cu_seqlen_prefill = None

        return speculative_logits

class DeepSeekMTP(torch.nn.Module):
    def __init__(self, lm_head, mtp_speculator):
        super().__init__()
        self.lm_head = lm_head
        self.mtp_speculator = mtp_speculator

    def forward(
        self,
        previous_hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        **speculator_params,
    ) -> torch.Tensor:
        """Forward pass of the DeepSeek MTP wrapper.

        Note: This module is currently disabled (returns early) as it's experimental and follows legacy TGI speculative decoding.
        """
        return

    def load(config, prefix: str, weights):
        lm_head = TensorParallelHead.load(config, prefix, weights) #lm_head weights="lm_head.weight"
        mtp_speculator = DeepSeekMultiTokenPredictor(config, "model", weights) #mtp weights="model.layers.61.****.weight"
        return DeepSeekMTP(lm_head, mtp_speculator)

"""
MTP callindg Example:
MTP layer = 1,
Notation:
    - H_t: token t's hidden states from main model forward
    - h_t: token t's hidden states from mtp forward
Prefill prompt = ABCD

Prefill stage:
    Main model forward:
        - input tokens = ABCD
        - main_hidden_states = H_A, H_B, H_C, H_D
        - next_input_ids (from next_token_chooser): E
        - kv_cache: () + ABCD

    MTP forward:
        - input tokens = BCD + E
        - input hidden states = H_A, H_B, H_C, H_D
        - kv_cache: () + BCDE
        # '()' is historical kv_cache, 'BCDE' is the new kv_cache
        - output hidden states = h_B, h_C, h_D, h_E
        - output speculative_id: F
Decode stage
Case1: accepted_id_num > 1 (accept speculative token from mtp + bonus golden token from main model):
    Main model forward:
        - input tokens = E + F
        - sampled token = FG
        - next_input_ids (from next_token_chooser): FG
        - kv_cache: (ABCD) + EF
        - hidden_states = H_E, H_F
    MTP forward:
        - input tokens = FG
        - input hidden states = H_E, H_F
        - kv_cache: (BCDE) + FG
        - output hidden states = h_F, h_G
        - output speculative_id: H
Case2: accepted_id_num = 1 (accept only the golden token from main model):
    Main model forward:
        - input tokens = E + F
        - sampled token = XY
        - next_input_ids (from next_token_chooser): X
        - kv_cache: (ABCD) + XY
        - hidden_states = H_E, H_F
    MTP forward:
        - input tokens = X
        - input hidden states = H_E
        - kv_cache: (BCDE) + X
        - output hidden states = h_X
        - output speculative_id: M
"""

"""
MTP callindg Example:
N_preidct = 2, reusing the MTP layer 61 for multiple MTP token prediction
Notation:
    - H_t: token t's Hidden states from main model forward
    - h_t: token t's hidden states from mtp forward
Prefill prompt = ABCD

Prefill stage:
    Main model forward:
        - input tokens = ABCD
        - main_hidden_states = H_A, H_B, H_C, H_D
        - next_input_ids (from next_token_chooser): E
        - kv_cache: () + ABCD

    MTP forward:
        - input tokens = BCD + E
        - input hidden states = H_A, H_B, H_C, H_D
        - kv_cache: () + BCDE
        # '()' is historical kv_cache, 'BCDE' is the new kv_cache
        - output hidden states = h_B, h_C, h_D, h_E
        - output speculative_id: F
Decode stage
Case1: accepted_id_num > 1 (accept speculative token from mtp + bonus golden token from main model):
    Main model forward:
        - input tokens = E + F
        - sampled token = FG
        - next_input_ids (from next_token_chooser): FG
        - kv_cache: (ABCD) + EF
        - hidden_states = H_E, H_F
    MTP forward:
        - input tokens = FG
        - input hidden states = H_E, H_F
        - kv_cache: (BCDE) + FG
        - output hidden states = h_F, h_G
        - output speculative_id: H
Case2: accepted_id_num = 1 (accept only the golden token from main model):
    Main model forward:
        - input tokens = E + F
        - sampled token = XY
        - next_input_ids (from next_token_chooser): X
        - kv_cache: (ABCD) + XY
        - hidden_states = H_E, H_F
    MTP forward:
        - input tokens = X
        - input hidden states = H_E
        - kv_cache: (BCDE) + X
        - output hidden states = h_X
        - output speculative_id: M
"""