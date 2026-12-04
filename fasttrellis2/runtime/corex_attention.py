"""Reference attention for the CoreX deployment, with bounded score storage."""
from functools import lru_cache
import math
import os
import torch
import torch.nn.functional as F

_original_sdpa = getattr(F.scaled_dot_product_attention, '_corex_original', F.scaled_dot_product_attention)


@lru_cache(maxsize=16)
def _fused_inference_available(device):
    return (getattr(torch, 'corex', False)
            and 'TG-V200' in torch.cuda.get_device_name(device)
            and os.environ.get('TRELLIS_COREX_FUSED_ATTENTION', '1') == '1')


def sdpa_reference(query, key, value, attn_mask=None, dropout_p=0.0,
                   is_causal=False, scale=None, enable_gqa=False, **kwargs):
    if query.device.type != 'cuda':
        return _original_sdpa(query, key, value, attn_mask=attn_mask,
                              dropout_p=dropout_p, is_causal=is_causal,
                              scale=scale, enable_gqa=enable_gqa, **kwargs)
    if kwargs:
        raise TypeError('Unsupported attention arguments: ' + ', '.join(kwargs))
    if enable_gqa and query.shape[-3] != key.shape[-3]:
        if key.shape[-3] != value.shape[-3] or query.shape[-3] % key.shape[-3]:
            raise ValueError('GQA requires equal K/V heads dividing the query head count')
        repeats = query.shape[-3] // key.shape[-3]
        key = key.repeat_interleave(repeats, dim=-3)
        value = value.repeat_interleave(repeats, dim=-3)
    q_length, k_length = query.shape[-2], key.shape[-2]
    if q_length == 0 or k_length == 0:
        return query.new_zeros((*query.shape[:-1], value.shape[-1]))
    # Only the long, unmasked BF16 inference path is validated on TG-V200.
    # Preserve the reference computation for coarse structure and shorter shapes.
    # The native fused kernel handles odd token counts without GEMM padding.
    if (not torch.is_grad_enabled() and query.ndim == key.ndim == value.ndim == 4
            and query.dtype == key.dtype == value.dtype == torch.bfloat16
            and query.shape[:2] == key.shape[:2] == value.shape[:2]
            and query.size(-1) == key.size(-1) == value.size(-1) == 128
            and k_length == value.size(-2) and q_length >= 10000 and k_length >= 256
            and attn_mask is None and not (dropout_p or is_causal or enable_gqa)
            and scale is None and _fused_inference_available(query.device)):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return _original_sdpa(query.contiguous(), key.contiguous(), value.contiguous())
    # CoreX's batched GEMM gives incorrect weighted sums for some unaligned
    # key counts. Keep every real token and add masked zero keys/values so the
    # reduction dimension is a multiple of 128.
    real_k_length = k_length
    padding = (-k_length) % 128
    if padding:
        key = F.pad(key, (0, 0, 0, padding), value=0)
        value = F.pad(value, (0, 0, 0, padding), value=0)
        k_length += padding
    batch_heads = math.prod(torch.broadcast_shapes(query.shape[:-2], key.shape[:-2]))
    max_scores = int(os.environ.get('TRELLIS_COREX_MAX_SCORE_ELEMENTS', 128 * 1024 * 1024))
    requested_chunk = int(os.environ.get('TRELLIS_COREX_QUERY_CHUNK', 512))
    chunk_size = max(1, min(requested_chunk, max_scores // max(1, batch_heads * k_length)))
    factor = query.shape[-1] ** -0.5 if scale is None else scale
    outputs = []
    with torch.autocast('cuda', enabled=False):
        key_transposed = key.float().transpose(-2, -1)
        value_float = value.float()
        for start in range(0, q_length, chunk_size):
            stop = min(start + chunk_size, q_length)
            scores = torch.matmul(query[..., start:stop, :].float(), key_transposed) * factor
            if is_causal:
                rows = torch.arange(start, stop, device=query.device)[:, None]
                columns = torch.arange(k_length, device=query.device)[None, :]
                scores = scores.masked_fill(columns > rows, float('-inf'))
            if attn_mask is not None:
                mask = attn_mask
                if mask.ndim >= 2 and mask.shape[-2] != 1:
                    mask = mask[..., start:stop, :]
                real_scores = scores[..., :real_k_length]
                real_scores = (real_scores.masked_fill(~mask, float('-inf'))
                               if mask.dtype == torch.bool else real_scores + mask.float())
                scores = (torch.cat((real_scores, scores[..., real_k_length:]), dim=-1)
                          if padding else real_scores)
            if padding:
                scores[..., real_k_length:] = float('-inf')
            # SDPA defines fully masked rows as zero. Handle exactly that case;
            # propagate any other NaN instead of hiding invalid arithmetic.
            fully_masked = torch.isneginf(scores).all(dim=-1, keepdim=True)
            safe_scores = torch.where(fully_masked, torch.zeros_like(scores), scores)
            weights = torch.softmax(safe_scores, dim=-1).masked_fill(fully_masked, 0)
            if dropout_p:
                weights = F.dropout(weights, p=dropout_p, training=True)
            outputs.append(torch.matmul(weights, value_float).to(query.dtype))
            del scores, weights
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-2)


def install():
    if getattr(torch, 'corex', False):
        torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, 'mha'):
            torch.backends.mha.set_fastpath_enabled(False)
        os.environ['ATTN_BACKEND'] = 'sdpa'
        os.environ['SPARSE_ATTN_BACKEND'] = 'sdpa'
        os.environ['SPARSE_CONV_BACKEND'] = 'flex_gemm'
        sdpa_reference._corex_original = _original_sdpa
        F.scaled_dot_product_attention = sdpa_reference
