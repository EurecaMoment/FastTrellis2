"""Padded SDPA preserving the order and lengths of packed sparse sequences."""
from collections import OrderedDict
import torch
import torch.nn.functional as F

_indices = OrderedDict()


def _maps(q_lengths, kv_lengths, device):
    signature = (tuple(q_lengths), tuple(kv_lengths), str(device))
    if signature in _indices:
        _indices.move_to_end(signature)
        return _indices[signature]
    q_max, kv_max = max(q_lengths), max(kv_lengths)
    q_offsets, kv_offsets = [], []
    q_total = kv_total = 0
    unpad = []
    for index, (q_len, kv_len) in enumerate(zip(q_lengths, kv_lengths)):
        q_offsets.append(q_total)
        kv_offsets.append(kv_total)
        unpad.extend(range(index * q_max, index * q_max + q_len))
        q_total += q_len
        kv_total += kv_len
    q_local = torch.arange(q_max)[None, :]
    kv_local = torch.arange(kv_max)[None, :]
    q_index = (q_local + torch.tensor(q_offsets)[:, None]).clamp_max(q_total - 1)
    kv_index = (kv_local + torch.tensor(kv_offsets)[:, None]).clamp_max(kv_total - 1)
    valid_keys = kv_local < torch.tensor(kv_lengths)[:, None]
    result = (q_index.flatten().to(device), kv_index.flatten().to(device),
              torch.tensor(unpad, dtype=torch.long, device=device), valid_keys.to(device))
    _indices[signature] = result
    if len(_indices) > 16:
        _indices.popitem(last=False)
    return result


def varlen_sdpa(q, k, v, q_lengths, kv_lengths):
    if q.shape[0] == 0 or k.shape[0] == 0:
        return q.new_zeros((q.shape[0], q.shape[1], v.shape[-1]))
    if getattr(torch, 'corex', False):
        from fasttrellis2.runtime.corex_attention import sdpa_reference as sdpa
    else:
        sdpa = F.scaled_dot_product_attention
    if len(q_lengths) == 1:
        return sdpa(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                    v.transpose(0, 1)[None])[0].transpose(0, 1).contiguous()
    q_index, kv_index, unpad, valid_keys = _maps(q_lengths, kv_lengths, q.device)
    batch = len(q_lengths)
    q_padded = q.index_select(0, q_index).reshape(batch, max(q_lengths), *q.shape[1:])
    k_padded = k.index_select(0, kv_index).reshape(batch, max(kv_lengths), *k.shape[1:])
    v_padded = v.index_select(0, kv_index).reshape(batch, max(kv_lengths), *v.shape[1:])
    output = sdpa(q_padded.transpose(1, 2), k_padded.transpose(1, 2),
                  v_padded.transpose(1, 2), attn_mask=valid_keys[:, None, None, :])
    output = output.transpose(1, 2).reshape(batch * max(q_lengths), q.shape[1], v.shape[-1])
    return output.index_select(0, unpad)
