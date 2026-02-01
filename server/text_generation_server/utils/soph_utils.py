import torch
import torch.nn.functional as F
import re
from loguru import logger
import concurrent.futures
# imported for reordering awq quanted weights and zeros
from text_generation_server.layers.awq.conversion_utils import (
    fast_awq_to_gptq_qweight,
    fast_awq_to_gptq_qzeros,
)

def cpu_rmsnorm(hidden_states, weight, variance_epsilon):
    # origin cpu
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + variance_epsilon)
    # convert into half-precision if necessary
    if weight.dtype in [torch.float16, torch.bfloat16]:
        hidden_states = hidden_states.to(weight.dtype)
    output = weight * hidden_states
    return output


def cpu_rope(x, cos, sin, mask_coeff):
    x_temp = torch.concat((x[..., 64:], x[..., :64]), dim=-1)
    x = x * cos + x_temp * mask_coeff * sin
    return x


def cpu_attn_decode(
    attention_out,
    q,
    k,
    v,
    k_cache,
    v_cache,
    cos,
    sin,
    input_lengths,
    save_slots,
    fetch_slots,
    mask,
    slots_size,
    mask_size,
    block_size,
    softmax_scale,
    func_type,
):

    logger.debug(f"softmax_scale : {softmax_scale}")
    # QK RoPE
    mask_coeff = torch.ones(128, dtype=torch.float16)
    mask_coeff[:64] *= -1.0

    kcache_fla = k_cache.flatten(0, 1)
    vcache_fla = v_cache.flatten(0, 1)
    logger.debug(f"v shape: {v.shape}")
    logger.debug(f"kcache_fla shape: {kcache_fla.shape}")
    logger.debug(f"vcache_fla shape: {vcache_fla.shape}")
    b_res = []
    for i in range(q.shape[0]):
        q_emb = cpu_rope(q[i], cos, sin, mask_coeff)
        k_emb = cpu_rope(k[i], cos, sin, mask_coeff)
        kcache_fla[save_slots[i][0]] = k_emb[i]
        vcache_fla[save_slots[i][0]] = v[i]
        # select concat kvcache
        k_cache_sel = kcache_fla[
            fetch_slots[i][0] : fetch_slots[i][0] + input_lengths[i]
        ]
        v_cache_sel = vcache_fla[
            fetch_slots[i][0] : fetch_slots[i][0] + input_lengths[i]
        ]
        logger.debug(f"k_cache_sel shape: {k_cache_sel.shape}")
        logger.debug(f"v_cache_sel shape: {v_cache_sel.shape}")
        # calc qk
        q_emb = q_emb[i].unsqueeze(1).contiguous()  # [32,1,128]
        k_cache_sel = k_cache_sel.permute(1, 2, 0).contiguous()  # [32,128,7]
        v_cache_sel = v_cache_sel.permute(1, 0, 2).contiguous()  # [32,7,128]
        logger.debug(f"k_cache_sel shape: {k_cache_sel.shape}")
        logger.debug(f"v_cache_sel shape: {v_cache_sel.shape}")

        q_emb = q_emb.contiguous().to("cuda:0")
        k_cache_sel = k_cache_sel.contiguous().to("cuda:0")
        v_cache_sel = v_cache_sel.contiguous().to("cuda:0")
        res = torch.matmul(q_emb, k_cache_sel) * softmax_scale
        logger.debug(f"res_qk shape: {res.shape}")
        # softmax qk
        res = F.softmax(res, dim=-1)
        res = torch.matmul(res, v_cache_sel)
        res = res.permute(1, 0, 2).contiguous().cpu()
        logger.debug(f"i: {i}, output shape: {res.shape}")
        b_res.append(res)
    res = torch.concat(b_res, dim=0)
    attention_out.copy_(res)
    logger.debug(f"{attention_out=}")
    logger.debug(f"{attention_out.shape}")

def copy_files(src_dir, dst_dir, exclude_ext=".safetensors"):
    import os, shutil
    if not os.path.exists(dst_dir):
        os.makedirs(dst_dir)
    for item in os.listdir(src_dir):
        src_path = os.path.join(src_dir, item)
        dst_path = os.path.join(dst_dir, item)
        if src_path.endswith(exclude_ext):
            continue
        if os.path.isdir(src_path):
            copy_files(src_path, dst_path, exclude_ext)
        else:
            shutil.copy2(src_path, dst_path)

def dequant(qweight, qzeros, scales, bits, groupsize):
    weight_split = torch.empty((qweight.shape[0]*(32//bits), qweight.shape[1]), dtype=torch.uint8)
    weight_split.view(qweight.shape[0], 32//bits, -1)[:] = qweight.unsqueeze(1) >> (torch.arange(32//bits) * bits).unsqueeze(1)
    weight_split &= 0xF

    # Optimize zeros splitting
    zeros_split = torch.empty((qzeros.shape[0], qzeros.shape[1] * (32//bits)), dtype=torch.uint8)
    zeros_split.view(qzeros.shape[0], -1, 32//bits)[:] = qzeros.unsqueeze(-1) >> (torch.arange(32//bits) * bits)
    zeros_split &= 0xF

    # z = z + 1
    zeros_split += 1

    # Optimize w = w - z
    zeros = zeros_split.repeat_interleave(groupsize, dim=0)
    dequant_weight = weight_split.to(torch.int8) - zeros

    # Optimize scale expansion and multiplication
    scale = scales.repeat_interleave(groupsize, dim=0)
    dequant_weight = dequant_weight * scale

    return dequant_weight.contiguous()

def reorder_mm_weight(tensor):
    tensor = tensor.t().contiguous().view(dtype=torch.uint8)
    return tensor

def reorder_mm_zeros(tensor):
    tensor = tensor.view(dtype=torch.int8)

    # seperate low 4bit and high and convert to int8
    low_4bits = tensor & 0xf
    high_4_bits = (tensor >> 4) & 0xf

    # concat low 4bit and high 4bit
    flatten_tensor = torch.zeros(tensor.shape[0], tensor.shape[1] * 2, dtype=torch.int8)
    flatten_tensor[:, ::2] = low_4bits
    flatten_tensor[:, 1::2] = high_4_bits

    # qzeros + 1 and transpose
    flatten_tensor = (flatten_tensor + 1).t()

    # convert int8 to int4
    qzeros = torch.zeros(flatten_tensor.shape[0], flatten_tensor.shape[1] // 2, dtype=torch.uint8)
    qzeros[:] = (flatten_tensor[:, ::2] & 0xf) | ((flatten_tensor[:, 1::2] & 0xf) << 4)

    return qzeros

def reorder_mm_scale(tensor, dtype=torch.float16):
    tensor = tensor.t().to(dtype).contiguous().view(dtype=torch.uint8)
    return tensor

def reorder_mm_bias(tensor, dtype=torch.float16):
    tensor = tensor.to(dtype).t().contiguous()
    return tensor

def reorder_mlp_qweight(tensor):
    tensor = tensor.t().contiguous().view(dtype=torch.uint8)
    return tensor

def reorder_mlp_qweight_down(tensor, groupsize):
    # Transpose it into byte-wise shape of r/groupsize, c, groupsize
    groupsize //= torch.iinfo(tensor.dtype).bits // 8
    r, c = tensor.shape
    tensor = tensor.view(-1, groupsize, c).permute(0, 2, 1).contiguous()
    tensor = tensor.view(-1, c * groupsize).view(dtype=torch.uint8)
    return tensor

def reorder_mlp_scales_up_gate(tensor, dtype=torch.float16):
    tensor = tensor.to(dtype).t().contiguous()
    return tensor

def reorder_mlp_qzeros_up_gate(tensor):
    return reorder_mm_zeros(tensor)

def reorder_mlp_scales_down(tensor, dtype=torch.float16):
    tensor = tensor.to(dtype).contiguous()
    return tensor

def reorder_mlp_qzeros_down(tensor):
    tensor = tensor.view(dtype=torch.int8)

    # seperate low 4bit and high and convert to int8
    low_4bits = tensor & 0xf
    high_4_bits = (tensor >> 4) & 0xf

    # concat low 4bit and high 4bit
    flatten_tensor = torch.zeros(tensor.shape[0], tensor.shape[1] * 2, dtype=torch.int8)
    flatten_tensor[:, ::2] = low_4bits
    flatten_tensor[:, 1::2] = high_4_bits

    # qzeros + 1 and transpose
    flatten_tensor = flatten_tensor + 1

    # convert int8 to int4
    qzeros = torch.zeros(flatten_tensor.shape[0] // 2, flatten_tensor.shape[1], dtype=torch.uint8)
    qzeros[:] = (flatten_tensor[::2, :] & 0xf) | ((flatten_tensor[1::2, :] & 0xf) << 4)

    return qzeros

def common_reorder_kernel(out_tensors: list, dtype, name, file, groupsize, quant_type=None):
    tensor = file.get_tensor(name)
    # If AWQ qweights and qzeros, need to convert to GPTQ format before reordering
    if quant_type == 'awq':
        if re.match('.*\.qweight$', name):
            tensor = fast_awq_to_gptq_qweight(tensor)
        elif re.match('.*\.qzeros$', name):
            tensor = fast_awq_to_gptq_qzeros(tensor)
    if re.match('.*\.self_attn.*\.qweight$', name):
        tensor = reorder_mm_weight(tensor)
    elif re.match('.*\.self_attn.*\.scales$', name):
        tensor = reorder_mm_scale(tensor, dtype)
    elif re.match('.*\.self_attn.*\.qzeros$', name):
        tensor = reorder_mm_zeros(tensor)
    elif re.match('.*\.self_attn.*\.bias$', name):
        tensor = reorder_mm_bias(tensor, dtype)
    elif re.match('.*\.mlp\.down_proj\.qweight$', name):
        tensor = reorder_mlp_qweight_down(tensor, groupsize)
    elif re.match('.*\.mlp.*\.qweight$', name):
        tensor = reorder_mlp_qweight(tensor)
    elif re.match('.*\.mlp\.(up|gate)_proj\.qzeros$', name):
        tensor = reorder_mlp_qzeros_up_gate(tensor)
    elif re.match('.*\.mlp\.down_proj\.qzeros$', name):
        tensor = reorder_mlp_qzeros_down(tensor)
    elif re.match('.*\.mlp\.(up|gate)_proj\.scales$', name):
        tensor = reorder_mlp_scales_up_gate(tensor, dtype)
    elif re.match('.*\.mlp\.down_proj\.scales$', name):
        tensor = reorder_mlp_scales_down(tensor, dtype)
    if tensor.dtype not in (torch.uint8, torch.int32) and tensor.dtype != dtype:
        tensor = tensor.to(dtype)
    out_tensors[name] = tensor
def llama_w4a16_reorder(src_weight_file, dst_weight_file, groupsize, dtype, quantize):
    from safetensors import safe_open
    from safetensors.torch import save_file
    new_tensors = {}
    with safe_open(src_weight_file, framework="pt", device="cpu") as f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(common_reorder_kernel, new_tensors, dtype, key, f, groupsize, quantize) for key in f.keys()]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    save_file(new_tensors, dst_weight_file)

def gptq_dequant_kernel(out_tensors: list, bits, groupsize, dtype, name, file):
    matched = re.match('(.*(self_attn|mlp)\..*_proj).qweight.*', name)
    if matched:
        prefix = matched.group(1)
        print(prefix)
        qweight = file.get_tensor(f'{prefix}.qweight')
        qzeros = file.get_tensor(f'{prefix}.qzeros')
        scales = file.get_tensor(f'{prefix}.scales')
        bias = file.get_tensor(f'{prefix}.bias').contiguous()
        tensor = dequant(qweight, qzeros, scales, bits, groupsize)
        if 'self_attn' in name:
            tensor = tensor.T.contiguous()
        out_tensors[f'{prefix}.weight'] = tensor.to(dtype)
        out_tensors[f'{prefix}.bias'] = bias.to(dtype)

def llama_w4a16_dequant(src_weight_file, dst_weight_file, bits, groupsize, dtype):
    from safetensors import safe_open
    from safetensors.torch import save_file
    new_tensors = {}
    with safe_open(src_weight_file, framework="pt", device="cpu") as f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(gptq_dequant_kernel, new_tensors, bits, groupsize, dtype, key, f) for key in f.keys()]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    save_file(new_tensors, dst_weight_file)

from text_generation_server.utils.quantization import _get_quantizer_config
def weight_reorder(model_id, quantize, dtype):
    from loguru import logger
    import os
    from text_generation_server.utils import dist

    quant_config = _get_quantizer_config(model_id, None)

    model_dir = os.getenv('HF_HOME', os.path.dirname(model_id.rstrip('/')))
    reorder_cache_pth = os.path.join(model_dir, '.reorder_cache')
    reorder_path = os.path.join(reorder_cache_pth, model_id.rstrip('/').split('/')[-1])
    if not os.path.exists(reorder_path) and dist.RANK == 0:
        logger.warning(f"Start weight reorder process...")
        if quantize in ["gptq", 'awq']:
            copy_files(model_id, reorder_path, ".safetensors")
            for filename in os.listdir(model_id):
                if filename.endswith(".safetensors"):
                    llama_w4a16_reorder(
                        os.path.join(model_id, filename),
                        os.path.join(reorder_path, filename),
                        quant_config.groupsize,
                        dtype,
                        quantize,
                    )
        logger.warning(f"Weight reorder success.")
    return reorder_path


def weight_dequant(model_id, quantize, dtype):
    from loguru import logger
    import os
    from text_generation_server.utils import dist

    quant_config = _get_quantizer_config(model_id, None)

    dequant_path = f"{model_id}-dequant"
    if not os.path.exists(dequant_path) and dist.RANK == 0:
        logger.warning(f"Start weight dequant process...")
        if quantize in ["gptq", 'awq']:
            copy_files(model_id, dequant_path, ".safetensors")
            for filename in os.listdir(model_id):
                if filename.endswith(".safetensors"):
                    llama_w4a16_dequant(
                        os.path.join(model_id, filename),
                        os.path.join(dequant_path, filename),
                        quant_config.bits,
                        quant_config.groupsize,
                        dtype
                    )
        logger.warning(f"Weight dequant success.")
    return dequant_path

class MaskManager:
    def __init__(self):
        self._mask_cache = {}

    @staticmethod
    def _get_cache_key(size: int, dtype: torch.dtype, device: torch.device, mask_type: str, diagonal: int = 0):
        return f"{mask_type}_{size}_{dtype}_{device.type}_{diagonal}"

    def get_inner_mask(self, size: int, dtype: torch.dtype, device: torch.device):
        key = self._get_cache_key(size, dtype, device, "inner")
        if key not in self._mask_cache:
            mask = torch.triu(torch.ones(size, size, dtype=dtype, device=device))
            self._mask_cache[key] = mask
        return self._mask_cache[key]

    def get_inter_mask(self, size: int, dtype: torch.dtype, device: torch.device, diagonal: int = -1):
        key = self._get_cache_key(size, dtype, device, "inter", diagonal)
        if key not in self._mask_cache:
            mask = torch.tril(torch.ones(size, size, dtype=dtype, device=device), diagonal=diagonal)
            self._mask_cache[key] = mask
        return self._mask_cache[key]

    def get_inter_core_mask(self, size: int, dtype: torch.dtype, device: torch.device, diagonal: int = -1):
        key = self._get_cache_key(size, dtype, device, "inter_core", diagonal)
        if key not in self._mask_cache:
            mask = torch.tril(torch.ones(size, size, dtype=dtype, device=device), diagonal=diagonal)
            self._mask_cache[key] = mask
        return self._mask_cache[key]

    def clear_cache(self):
        self._mask_cache.clear()

mask_manager = MaskManager()