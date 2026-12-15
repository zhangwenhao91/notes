"""Simplest FlashAttention forward core for Ascend 950 (Cube + Vector).

Simplified from tilelang-asc examples/ascend/flash_attention/core.py:
one Q/K/V tile size (128), float32 output, no LSE, no manual schedule,
no SIMD latency hints -- only the algorithm skeleton:

    for each KV tile:
        S = Q @ K^T                      (Cube)
        P = online-softmax(S), packed NZ (Vector/SIMD)
        O += P @ V, rescaled by alpha    (Cube + Vector)
    O /= l                               (normalize, write back)

Shapes: Q [q_len, D], K/V [kv_len, D], O [q_len, D] (single head; batch/heads
are the caller's job). Constraints: D == 128, q_len % 128 == 0, kv_len % 128 == 0.
BF16 in, FP32 accumulate. No causal mask.

The SIMD softmax handles one query row per loop iteration (no manual unroll).
The stride was measured on 950RP and is a <0.5% effect whose sign depends on
the shape -- not a real optimization lever:

  * pure-AIV micro kernel: unroll=1 fastest (4.34 ns/row), unroll=2 2.11x
    slower, unroll=4 1.76x slower, with aiv_vec >= 99.5% throughout.
  * upstream tilelang-asc core.py, full kernel: stride 2 is +0.30% faster at
    S=4096 but -0.37% slower at S=65536; outputs bitwise identical both ways.

So the loop stays un-unrolled, but read that as "no measurable benefit to
unrolling", NOT "unrolling is harmful" -- the micro-kernel penalty does not
carry over to the full pipeline.

Usage:
    import tilelang
    from core import flash_attention_fwd
    kernel = tilelang.compile(flash_attention_fwd(q_len, kv_len), target="ascend", out_idx=-1)
    o = kernel(q, k, v)  # bf16 [q_len,128], [kv_len,128], [kv_len,128] -> fp32 [q_len,128]
"""

import math

import tilelang.ascend.language as T
from tilelang.layout import make_ascend_compact_nz_layout
from tilelang.ascend.language import simd as S

BR = 128  # query tile rows (whole tile, split across the two AIVs)
BC = 128  # kv tile rows
ROWS = BR // 2  # rows held per AIV: the L0C->UB dual_copy is an M-split
VL = 64  # Ascend fp32 SIMD lane count (2048-bit register)


def flash_attention_fwd(q_len, kv_len, head_dim=128, *, num_blocks=None, num_stages=2):
    D = head_dim
    dtype = "bfloat16"
    accum = "float32"
    scale = 1.0 / math.sqrt(head_dim)

    assert D == 128, "the SIMD NZ packing path is hardcoded to head_dim == 128"
    assert q_len % BR == 0 and kv_len % BC == 0

    NUM_M_TILES = q_len // BR
    NUM_KV = kv_len // BC
    NUM_BLOCKS = NUM_M_TILES if num_blocks is None else num_blocks
    assert NUM_BLOCKS > 0 and NUM_M_TILES % NUM_BLOCKS == 0
    TILES_PER_BLOCK = NUM_M_TILES // NUM_BLOCKS

    # -- one KV-tile step ------------------------------------------------------

    @T.macro
    def qk(kv, K, Q_shared, K_shared, qk_a_l0, qk_b_l0, qk_acc_l0c, S_ub):
        T.copy(K[kv * BC : (kv + 1) * BC, 0:D], K_shared[0:BC, 0:D])
        T.copy(Q_shared[0:BR, 0:D], qk_a_l0)
        T.copy(K_shared[0:BC, 0:D], qk_b_l0)
        T.gemm(qk_a_l0, qk_b_l0, qk_acc_l0c, transpose_B=True, clear_accum=True)
        T.dual_copy(qk_acc_l0c, S_ub[0:ROWS, 0:BC])  # L0C -> UB, M-split: 64 of the 128 rows per AIV

    @T.macro
    def softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub, old_m_ub, row_sum_ub):
        # S (fp32, scaled) -> row max / exp / row sum; probabilities written
        # straight into P_nz_ub in compact NZ layout for the PV GEMM.
        with T.SimdVF():
            mask_all = S.pset(32, "PAT_ALL")  # all 64 fp32 lanes
            mask_one = S.pset(32, "PAT_VL1")  # lane 0 only (scalar store)
            mask_b16 = S.pset(16, "PAT_ALL")  # all 128 bf16 lanes (for 16-bit elems PAT_ALL == PAT_VL128)
            dst_ptr = S.make_ubuf_ptr(T.access_ptr(P_nz_ub[0, 0], "w", ROWS + 1, BC), dtype)

            # save the running max of the previous KV tile (m_old), as a 64-lane
            # vector whose lane i is row i's max
            S.vsts(old_m_ub[0], S.vld(m_ub[0], "NORM"), mask_all, "NORM_B32")

            # ---- pass 1: scale each row and reduce its max into m_ub[r] ----
            for r in range(ROWS):
                # one fp32 register = 64 lanes, so a 128-column row is two loads
                s_lo = S.vmuls(S.vld(S_ub[r, 0], "NORM"), T.float32(scale), mask_all)  # cols 0..63
                s_hi = S.vmuls(S.vld(S_ub[r, VL], "NORM"), T.float32(scale), mask_all)  # cols 64..127
                S.vsts(S_ub[r, 0], s_lo, mask_all, "NORM_B32")  # write scaled scores back for pass 2
                S.vsts(S_ub[r, VL], s_hi, mask_all, "NORM_B32")
                # lane-wise combine of the two halves, then cross-lane max -> one scalar
                row_max = S.vcmax(S.vmax(s_lo, s_hi, mask_all), mask_all)
                S.vsts(m_ub[r], row_max, mask_one, "ONEPT_B32")

            # merge this tile's per-row maxima with the running max: m_new = max(m_old, blk_max)
            S.mem_bar("VST_VLD")
            S.vsts(m_ub[0], S.vmax(S.vld(m_ub[0], "NORM"), S.vld(old_m_ub[0], "NORM"), mask_all), mask_all, "NORM_B32")
            S.mem_bar("VST_VLD")

            # ---- pass 2: exp(s - m_new), row sum, and NZ-pack the probabilities ----
            for r in range(ROWS):
                row_max = S.vld(m_ub[r], "BRC_B32")  # broadcast this row's max to all lanes
                p_even, p_odd = S.vld2(S_ub[r, 0], "DINTLV_B32")  # deinterleave into even/odd columns
                e_even = S.vexpdif(p_even, row_max, mask_all)  # exp(s - m_new)
                e_odd = S.vexpdif(p_odd, row_max, mask_all)
                row_sum = S.vcadd(S.vadd(e_even, e_odd, mask_all), mask_all)
                S.vsts(row_sum_ub[r], row_sum, mask_one, "ONEPT_B32")
                # bf16 cast, then interleave even/odd back into a 128-wide NZ row
                c_even = S.vcvt(e_even, dtype, mask_all, sat=False, part=0)
                c_odd = S.vcvt(e_odd, dtype, mask_all, sat=False, part=1)
                bits = S.vor(T.reinterpret(c_even, "uint16x128"), T.reinterpret(c_odd, "uint16x128"), mask_b16)
                dst_ptr = S.vsstb(T.reinterpret(bits, "bfloat16x128"), dst_ptr, T.int32(((ROWS + 1) << 16) | 1), mask_b16, update=True)

            S.mem_bar("VST_VLD")
            # alpha = exp(m_old - m_new); l = l * alpha + blk_sum (all 64 rows at once)
            alpha = S.vexpdif(S.vld(old_m_ub[0], "NORM"), S.vld(m_ub[0], "NORM"), mask_all)
            S.vsts(alpha_ub[0], alpha, mask_all, "NORM_B32")
            S.vsts(l_ub[0], S.vadd(S.vmul(S.vld(l_ub[0], "NORM"), alpha, mask_all), S.vld(row_sum_ub[0], "NORM"), mask_all), mask_all, "NORM_B32")

    @T.macro
    def pv(kv, V, P_shared, V_shared, pv_a_l0, pv_b_l0, pv_acc_l0c, O_tmp_ub):
        T.copy(V[kv * BC : (kv + 1) * BC, 0:D], V_shared[0:D, 0:BC], transpose=True)
        T.copy(P_shared[0:BR, 0:BC], pv_a_l0)
        T.copy(V_shared[0:D, 0:BC], pv_b_l0)
        T.gemm(pv_a_l0, pv_b_l0, pv_acc_l0c, transpose_B=True, clear_accum=True)
        T.dual_copy(pv_acc_l0c, O_tmp_ub[0:ROWS, 0:D])

    @T.macro
    def accumulate_output(O_tmp_ub, O_ub, alpha_ub):
        # O = O * alpha + O_partial
        with T.SimdVF():
            mask_all = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                alpha = S.vld(alpha_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    updated = S.vadd(S.vmul(alpha, S.vld(O_ub[i, c], "NORM"), mask_all), S.vld(O_tmp_ub[i, c], "NORM"), mask_all)
                    S.vsts(O_ub[i, c], updated, mask_all, "NORM_B32")

    # -- per-M-tile helpers ----------------------------------------------------

    @T.macro
    def init_m_l(m_ub, l_ub):
        with T.SimdVF():
            mask_all = S.pset(32, "PAT_ALL")
            S.vsts(l_ub[0], S.vdup(T.float32(0.0), accum, mask_all), mask_all, "NORM_B32")
            S.vsts(m_ub[0], S.vdup(-T.infinity(accum), accum, mask_all), mask_all, "NORM_B32")

    @T.macro
    def clear_O_ub(O_ub):
        with T.SimdVF():
            mask_all = S.pset(32, "PAT_ALL")
            zero = S.vdup(T.float32(0.0), accum, mask_all)
            for i in range(ROWS):
                for c in range(0, D, VL):
                    S.vsts(O_ub[i, c], zero, mask_all, "NORM_B32")

    @T.macro
    def finalize(mt, O, O_ub, l_ub):
        with T.SimdVF():
            mask_all = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                denom = S.vld(l_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    S.vsts(O_ub[i, c], S.vdiv(S.vld(O_ub[i, c], "NORM"), denom, mask_all), mask_all, "NORM_B32")
        T.dual_copy(O_ub[0:ROWS, 0:D], O[mt * BR : (mt + 1) * BR, 0:D])

    # -- kernel ------------------------------------------------------------------

    @T.prim_func
    def main(
        Q: T.Buffer((q_len, D), dtype),
        K: T.Buffer((kv_len, D), dtype),
        V: T.Buffer((kv_len, D), dtype),
        O: T.Buffer((q_len, D), accum),
    ):
        with T.Kernel(NUM_BLOCKS) as bx:
            Q_shared = T.alloc_l1((BR, D), dtype)
            K_shared = T.alloc_l1((BC, D), dtype)
            V_shared = T.alloc_l1((D, BC), dtype)
            P_shared = T.alloc_l1((BR, BC), dtype)

            qk_a_l0 = T.alloc_l0a((BR, D), dtype)
            qk_b_l0 = T.alloc_l0b((BC, D), dtype)
            pv_a_l0 = T.alloc_l0a((BR, BC), dtype)
            pv_b_l0 = T.alloc_l0b((D, BC), dtype)
            qk_acc_l0c = T.alloc_l0c((BR, BC), accum)
            pv_acc_l0c = T.alloc_l0c((BR, D), accum)

            S_ub = T.alloc_shared((ROWS, BC), accum)
            P_nz_ub = T.alloc_shared((ROWS + 1, BC), dtype)
            T.annotate_layout({P_nz_ub: make_ascend_compact_nz_layout(P_nz_ub)})
            O_tmp_ub = T.alloc_shared((ROWS, D), accum)
            O_ub = T.alloc_shared((ROWS, D), accum)
            m_ub = T.alloc_shared((ROWS,), accum)
            l_ub = T.alloc_shared((ROWS,), accum)
            alpha_ub = T.alloc_shared((ROWS,), accum)
            old_m_ub = T.alloc_shared((ROWS,), accum)
            row_sum_ub = T.alloc_shared((ROWS,), accum)
            T.annotate_buffer_versions(
                {
                    K_shared: 3,
                    V_shared: 3,
                    qk_acc_l0c: 2,
                    pv_acc_l0c: 2,
                    S_ub: 3,
                    P_nz_ub: 2,
                    alpha_ub: 3,
                    O_tmp_ub: 2,
                }
            )

            for local_mt in T.serial(TILES_PER_BLOCK):
                mt = bx * TILES_PER_BLOCK + local_mt
                T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])
                init_m_l(m_ub, l_ub)
                clear_O_ub(O_ub)

                for kv in T.Pipelined(NUM_KV, num_stages=num_stages, annotations={"enable_offset": True}):
                    qk(kv, K, Q_shared, K_shared, qk_a_l0, qk_b_l0, qk_acc_l0c, S_ub)
                    softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub, old_m_ub, row_sum_ub)
                    T.dual_copy(P_nz_ub[0:ROWS, 0:BC], P_shared[0:BR, 0:BC])  # NZ UB -> L1
                    pv(kv, V, P_shared, V_shared, pv_a_l0, pv_b_l0, pv_acc_l0c, O_tmp_ub)
                    accumulate_output(O_tmp_ub, O_ub, alpha_ub)

                finalize(mt, O, O_ub, l_ub)

    return main


if __name__ == "__main__":
    # Correctness self-test: python core.py  (needs NPU + torch_npu)
    import torch
    import torch_npu  # noqa: F401

    import tilelang

    SEQ = 256
    D = 128
    torch.manual_seed(42)
    q = torch.randn(SEQ, D, dtype=torch.bfloat16, device="npu")
    k = torch.randn(SEQ, D, dtype=torch.bfloat16, device="npu")
    v = torch.randn(SEQ, D, dtype=torch.bfloat16, device="npu")

    kernel = tilelang.compile(flash_attention_fwd(SEQ, SEQ), target="ascend", out_idx=-1)
    o = kernel(q, k, v)
    torch.npu.synchronize()

    ref = torch.nn.functional.scaled_dot_product_attention(
        q.unsqueeze(0).unsqueeze(0), k.unsqueeze(0).unsqueeze(0), v.unsqueeze(0).unsqueeze(0)
    ).squeeze(0).float()
    rel = ((o - ref).abs().max() / ref.abs().max()).item()
    print(f"flash_attention_fwd (S={SEQ}, D={D}): max relative error = {rel:.4%} -> {'PASS' if rel < 0.02 else 'FAIL'}")

