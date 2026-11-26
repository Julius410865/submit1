"""Stand-in for `flash_attn.flash_attn_varlen_func`, the only flash-attn symbol SeedVR2's DiT imports (models/dit_v2/attention.py).
Our code, not the flash-attn package: packed variable-length sequences (SeedVR2's window attention) run through PyTorch SDPA.
Windows of equal length -> one batched SDPA call; unequal windows (full-HD frames do not split evenly) -> one SDPA call per window,
with no padding and no dense mask, so PyTorch can pick its flash / memory-efficient kernels."""
import torch.nn.functional as F
import torch


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None, dropout_p=0.0, softmax_scale=None,
                           causal=False, **kwargs):
    lq = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).tolist(); lk = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).tolist()
    sc = None if softmax_scale is None else float(softmax_scale); H, D = q.shape[1], q.shape[2]
    if len(set(lq)) == 1 and len(set(lk)) == 1:
        n, a, b = len(lq), lq[0], lk[0]
        o = F.scaled_dot_product_attention(q.view(n, a, H, D).transpose(1, 2), k.view(n, b, H, D).transpose(1, 2), v.view(n, b, H, D).transpose(1, 2),
                                           scale=sc, is_causal=bool(causal))
        return o.transpose(1, 2).reshape(n * a, H, D)
    outs, qo, ko = [], 0, 0
    for a, b in zip(lq, lk):
        outs.append(F.scaled_dot_product_attention(q[qo:qo + a].transpose(0, 1)[None], k[ko:ko + b].transpose(0, 1)[None], v[ko:ko + b].transpose(0, 1)[None],
                                                   scale=sc, is_causal=bool(causal))[0].transpose(0, 1))
        qo += a; ko += b
    return torch.cat(outs, 0)
