"""Minimal TileLang MHA forward kernel for Huawei Ascend 950 (950RP, dav-3510).

    O = softmax(Q @ K^T / sqrt(D)) @ V

Fixed shape B=1, H=2, S=64, D=64.  Q/K/V are bfloat16; all math and the
output O are float32.  The four tensors are 1-D row-major flattening of
[B*H, S, D], i.e. length B*H*S*D.

Design goals: pure TileLang DSL, readable, one @T.prim_func, SIMT on the
Unified Buffer only -- no C++, no AscendC intrinsics, no Cube/L1/L0 tiling,
no pipelines, no online softmax.  All scores are materialized, so this is
NOT FlashAttention and is not meant to be fast.  The idioms follow the
official Ascend examples (examples/ascend/example_vecadd.py,
example_rmsnorm.py).

Per block (= one (batch, head) pair) we run 64 SIMT threads and let thread
`i` own query row `i` end to end:

    scores[i, j]  = sum_d Q[i, d] * K[j, d] * scale     (UB scratch p_ub)
    probs[i, j]   = exp(scores[i, j] - max_j scores) / sum
    O[i, d]       = sum_j probs[i, j] * V[j, d]

Row-local scalars (row_max, row_sum, acc) keep every reduction race-free;
the compiler still inserts asc_syncthreads() around the UB phases, and with
threads == seq_len no thread diverges around them.
"""

import math

import torch

try:
    import torch_npu  # noqa: F401  # registers the "npu" device in PyTorch
except ImportError:  # allow importing this file on machines without an NPU stack
    pass

import tilelang
import tilelang.ascend.language as T

B, H, S, D = 1, 2, 64, 64


def build_mha(batch=B, heads=H, seq_len=S, head_dim=D):
    assert batch * heads <= 32, "one block per (batch, head); 950 has 32 vector cores"
    scale = 1.0 / math.sqrt(head_dim)
    tokens = seq_len * head_dim  # elements of one (batch, head) slice
    dtype = "bfloat16"
    accum = "float32"

    @T.prim_func
    def main(
        Q: T.Tensor((batch * heads * seq_len * head_dim,), dtype),
        K: T.Tensor((batch * heads * seq_len * head_dim,), dtype),
        V: T.Tensor((batch * heads * seq_len * head_dim,), dtype),
        O: T.Tensor((batch * heads * seq_len * head_dim,), accum),
    ):
        with T.Kernel(batch * heads) as bh:
            # UB tiles: Q/K/V and P (scores then probabilities) and O.
            q_ub = T.alloc_shared((tokens,), dtype)
            k_ub = T.alloc_shared((tokens,), dtype)
            v_ub = T.alloc_shared((tokens,), dtype)
            p_ub = T.alloc_shared((seq_len * seq_len,), accum)
            o_ub = T.alloc_shared((tokens,), accum)

            # GM -> UB
            T.copy(Q[bh * tokens : (bh + 1) * tokens], q_ub)
            T.copy(K[bh * tokens : (bh + 1) * tokens], k_ub)
            T.copy(V[bh * tokens : (bh + 1) * tokens], v_ub)

            with T.SimtVF(threads=seq_len):
                for i in T.Parallel(seq_len):
                    # thread i owns query row i; all reductions are thread-local
                    row_max = T.alloc_local((1,), accum)
                    row_sum = T.alloc_local((1,), accum)
                    acc = T.alloc_local((1,), accum)
                    row_max[0] = -T.infinity(accum)
                    row_sum[0] = T.float32(0)

                    # 1) scores = Q @ K^T * scale, written row-major into p_ub
                    for j in range(seq_len):
                        acc[0] = T.float32(0)
                        for d in range(head_dim):
                            acc[0] += q_ub[i * head_dim + d].astype(accum) * k_ub[j * head_dim + d].astype(accum)
                        acc[0] = acc[0] * scale
                        p_ub[i * seq_len + j] = acc[0]
                        row_max[0] = T.max(row_max[0], acc[0])

                    # 2) stable softmax over the row
                    for j in range(seq_len):
                        acc[0] = T.exp(p_ub[i * seq_len + j] - row_max[0])
                        p_ub[i * seq_len + j] = acc[0]
                        row_sum[0] += acc[0]
                    for j in range(seq_len):
                        p_ub[i * seq_len + j] = p_ub[i * seq_len + j] / row_sum[0]

                    # 3) O = P @ V
                    for d in range(head_dim):
                        acc[0] = T.float32(0)
                        for j in range(seq_len):
                            acc[0] += p_ub[i * seq_len + j] * v_ub[j * head_dim + d].astype(accum)
                        o_ub[i * head_dim + d] = acc[0]

            # UB -> GM
            T.copy(o_ub, O[bh * tokens : (bh + 1) * tokens])

    return main


def main():
    assert torch.npu.is_available(), "No usable Ascend NPU found (check the CANN environment and torch_npu)."
    torch.manual_seed(42)

    n = B * H * S * D
    q = torch.randn(n, device="npu", dtype=torch.bfloat16)
    k = torch.randn(n, device="npu", dtype=torch.bfloat16)
    v = torch.randn(n, device="npu", dtype=torch.bfloat16)

    print(f"Compiling TileLang MHA (B={B}, H={H}, S={S}, D={D}) ...")
    kernel = tilelang.compile(build_mha(), target="ascend", out_idx=-1)

    o = kernel(q, k, v)
    torch.npu.synchronize()

    # Independent FP32 reference in plain PyTorch.
    q4 = q.float().view(B, H, S, D)
    k4 = k.float().view(B, H, S, D)
    v4 = v.float().view(B, H, S, D)
    ref = torch.softmax(q4 @ k4.transpose(-1, -2) / math.sqrt(D), dim=-1) @ v4
    got = o.float().view(B, H, S, D)

    max_diff = (got - ref).abs().max().item()
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)
    print("PASS: TileLang MHA matches the PyTorch FP32 reference.")
    print(f"max abs diff = {max_diff:.3e}, output shape = {tuple(got.shape)}, dtype = torch.float32")


if __name__ == "__main__":
    main()
