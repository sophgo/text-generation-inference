import torch
import torch.nn.functional as F

from loguru import logger


def cpu_rope(x, cos, sin, mask_coeff):
    x_temp = torch.concat((x[..., 64:], x[..., :64]), dim=-1)
    x = x * cos + x_temp * mask_coeff * sin
    return x

def cpu_decode_process(attention_out, q, k, v, k_cache, v_cache,
                                        cos, sin, input_lengths, save_slots, fetch_slots, mask,
                                        slots_size, mask_size, block_size, softmax_scale):
        logger.error(f'{q=}')
        logger.error(f'{k=}')
        logger.error(f'{v=}')
        logger.error(f'{k_cache=}')
        logger.error(f'{v_cache=}')
        logger.error(f'{cos=}')
        logger.error(f'{sin=}')
        logger.error(f'{input_lengths=}')
        logger.error(f'{save_slots=}')
        logger.error(f'{fetch_slots=}')
        logger.error(f'{softmax_scale=}')


        logger.warning(f'softmax_scale : {softmax_scale}')
        # QK RoPE
        mask_coeff = torch.ones(128, dtype=torch.float16)
        mask_coeff[:64] *= -1.

        kcache_fla = k_cache.flatten(0,1)
        vcache_fla = v_cache.flatten(0,1)
        logger.warning(f'v shape: {v.shape}')
        logger.warning(f'kcache_fla shape: {kcache_fla.shape}')
        logger.warning(f'vcache_fla shape: {vcache_fla.shape}')
        b_res = []
        for i in range(q.shape[0]):
            q_emb = cpu_rope(q[i], cos, sin, mask_coeff)
            k_emb = cpu_rope(k[i], cos, sin, mask_coeff)
            logger.error(f'{save_slots.shape}, {k_emb.shape}, {kcache_fla.shape}')
            kcache_fla[save_slots[i][0]] = k_emb[i]
            vcache_fla[save_slots[i][0]] = v[i]
            # select concat kvcache
            k_cache_sel = kcache_fla[fetch_slots[i][0]:fetch_slots[i][0]+input_lengths[i]]
            v_cache_sel = vcache_fla[fetch_slots[i][0]:fetch_slots[i][0]+input_lengths[i]]
            logger.warning(f'k_cache_sel shape: {k_cache_sel.shape}')
            logger.warning(f'v_cache_sel shape: {v_cache_sel.shape}')
            # calc qk
            q_emb = q_emb[i].unsqueeze(1).contiguous()#[32,1,128]
            k_cache_sel = k_cache_sel.permute(1, 2, 0).contiguous()#[32,128,7]
            v_cache_sel = v_cache_sel.permute(1, 0, 2).contiguous()#[32,7,128]
            logger.warning(f'k_cache_sel shape: {k_cache_sel.shape}')
            logger.warning(f'v_cache_sel shape: {v_cache_sel.shape}')

            q_emb = q_emb.contiguous().to('cuda:0')
            k_cache_sel = k_cache_sel.contiguous().to('cuda:0')
            v_cache_sel = v_cache_sel.contiguous().to('cuda:0')
            res = torch.matmul(q_emb, k_cache_sel) * softmax_scale
            logger.warning(f'res_qk shape: {res.shape}')
            # softmax qk
            res = F.softmax(res, dim=-1)
            res = torch.matmul(res, v_cache_sel)
            res = res.permute(1,0,2).contiguous().cpu()
            logger.warning(f'i: {i}, output shape: {res.shape}')
            b_res.append(res)
        res = torch.concat(b_res, dim=0)
        attention_out.copy_(res)
        logger.error(f'{attention_out=}')
        logger.error(f'{attention_out.shape}')

def func():
    qkv = torch.load("tpu/qkv.pth.pth", map_location="cpu")
    query, key, value = qkv.split(
        [4096, 4096, 4096],
        dim=1,
    )
    query = query.view(-1, 32, 128).contiguous()
    kv_view = lambda x: x.view(-1, 32, 128)
    key = kv_view(key).contiguous()
    value = kv_view(value).contiguous()

    attn_output = torch.empty_like(query)

    k_cache = torch.load("tpu/k_cache.pth.pth", map_location="cpu")
    v_cache = torch.load("tpu/v_cache.pth.pth", map_location="cpu")

    cos = torch.load("tpu/cos.pth.pth", map_location="cpu")
    sin = torch.load("tpu/sin.pth.pth", map_location="cpu")

    input_lengths = torch.tensor([7, 7], dtype=torch.long)
    fetch_slot = torch.tensor([[0], [16]], dtype=torch.long)
    save_slot = torch.tensor([[6], [22]], dtype=torch.long)

    softmax_scale = 128**-0.5

    cpu_decode_process(
        attn_output,
        query,
        key,
        value,
        k_cache,
        v_cache,
        cos,
        sin,
        input_lengths,
        save_slot,
        fetch_slot,
        None,
        None,
        None,
        None,
        softmax_scale,
    )

func()
attn_output = torch.load("gpu/attn_output.pth.pth", map_location="cpu")
logger.warning(f'{attn_output}')


attn_output = torch.load("tpu/attn_output.pth.pth", map_location="cpu")
logger.warning(f'{attn_output}')