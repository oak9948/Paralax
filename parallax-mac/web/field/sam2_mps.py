"""Faster, smaller SAM 2 memory attention on Apple Silicon (MPS).

Each robot's 4096 queries attend over ~28,000 memory tokens, and Metal builds the
whole attention matrix: most of SAM 2's time on a Mac. Two changes, both exact up
to rounding:

- Memory values are 64-d and get projected to 256-d before attention. Attention
  weights sum to 1, so projecting after it gives the same answer with a quarter of
  the second matmul (2102 does the same for SAM 3 on AMD: ROCM_SAM3_DEFER_V).
- One robot at a time instead of a batch, so one robot's matrix is in memory.

SAM2_MPS_ATTENTION=0 turns it off."""
from __future__ import annotations

import math
import os


def install_mps_attention() -> bool:
    if os.environ.get("SAM2_MPS_ATTENTION", "1") == "0":
        return False
    import torch
    from sam2.modeling.sam import transformer as T

    if getattr(T.RoPEAttention.forward, "_frc_mps", False):
        return True
    original = T.RoPEAttention.forward

    def forward(self, q, k, v, num_k_exclude_rope: int = 0):
        if q.device.type != "mps" or self.training or self.num_heads != 1:
            return original(self, q, k, v, num_k_exclude_rope)
        n_q = q.shape[-2]
        if self.freqs_cis.shape[0] != n_q:
            side = int(n_q ** 0.5)
            self.freqs_cis = self.compute_cis(end_x=side, end_y=side)
        self.freqs_cis = self.freqs_cis.to(q.device)
        n_rope = k.shape[-2] - num_k_exclude_rope
        defer_v = v.shape[-1] < self.internal_dim
        vals = v if defer_v else self.v_proj(v)
        out = []
        for b in range(q.shape[0]):
            qb = self.q_proj(q[b:b + 1])[:, None]
            kb = self.k_proj(k[b:b + 1])[:, None]
            qb, k_rope = T.apply_rotary_enc(qb, kb[:, :, :n_rope], freqs_cis=self.freqs_cis,
                                            repeat_freqs_k=self.rope_k_repeat)
            kb = torch.cat([k_rope, kb[:, :, n_rope:]], dim=2)
            # By hand: on MPS scaled_dot_product_attention returns the query's width
            # when the values are narrower than the queries. Autocast is off here
            # because it runs softmax in fp32 (48 vs 29 ms); fp16 keeps more
            # precision than bf16 for weights in 0..1.
            with torch.autocast("mps", enabled=False):
                half = torch.float16 if qb.dtype in (torch.bfloat16, torch.float16) else qb.dtype
                qb = (qb[:, 0] / math.sqrt(qb.shape[-1])).to(half)
                att = torch.bmm(qb, kb[:, 0].to(half).transpose(1, 2)).softmax(dim=-1)
                out.append(torch.bmm(att, vals[b:b + 1].to(half)))
        res = torch.cat(out)
        return self.out_proj(self.v_proj(res) if defer_v else res)

    forward._frc_mps = True
    T.RoPEAttention.forward = forward
    return True


def limit_memory_frames(predictor, n: int) -> None:
    """Attend to the ``n`` most recent memories instead of SAM 2's 7 (prompted
    frames are always kept). Memory attention is most of SAM 2's time on a Mac and
    scales with this. The learned per-age embeddings keep their meaning: age k
    uses the same row as before."""
    import torch
    full = int(predictor.num_maskmem)
    if not 2 <= n < full:
        return
    with torch.no_grad():
        predictor.maskmem_tpos_enc = torch.nn.Parameter(
            predictor.maskmem_tpos_enc[full - n:].clone(), requires_grad=False)
    predictor.num_maskmem = n
