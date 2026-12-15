"""Pure-AIV microbenchmark: isolate the softmax scale + cross-lane max reduction.

Why: on the full FlashAttention kernel (S=65536) the A/B of softmax_unroll was
1.0000x because mad and aiv_vec both sat at ~65% -- the bottleneck is the
Cube<->Vector pipeline, not the vcmax latency. This micro kernel removes the
Cube GEMMs entirely so the SIMD reduce chain is the only work on the AIV, and
the vcmax latency has nowhere to hide.

What one "row" of work is (identical instruction template to core.py's softmax):
    lo = S.vld(S_ub[r, 0],  "NORM") * scale     # 64 fp32 lanes
    hi = S.vld(S_ub[r, VL], "NORM") * scale     # the other 64 columns
    store both halves (same store pressure as the real kernel)
    m = vcmax(vmax(lo, hi))                     # lane-wise then cross-lane
    vsts(m_ub[r], m, mask=ONEPT)                # single scalar per row

The whole 64-row tile is reduced `iters` times per block. S_ub is loaded once
from GM and never modified, so GM bandwidth cannot become the bottleneck and
every iteration is numerically identical (so the result is checkable).

Correctness: (Q * scale).amax(dim=-1) is an exact fp32 max, and vcmax is an
exact max too, so the output should match torch BITWISE (barring NaNs).

Usage (on 950RP):
    python micro_softmax.py                      # unroll 1 / 2 / 4, iters=1024
    python micro_softmax.py --iters 4096 --repeat 30
    python micro_softmax.py --unrolls 1 2 --no-perf
"""

import argparse
import math
import statistics

import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.profiler import do_bench

ROWS = 64  # rows per tile, per block
BC = 128  # columns per row -> 2 SIMD registers of 64 fp32 lanes
VL = 64
SCALE = 1.0 / math.sqrt(BC)


def build(unroll: int, iters: int, blocks: int):
    assert unroll in (1, 2, 4)
    assert ROWS % unroll == 0
    assert iters > 0 and blocks > 0

    @T.macro
    def row_max(r, S_ub, S_scaled, m_ub):
        # one independent reduce chain; inlined at every call site so that
        # unroll=2/4 gives straight-line independent chains, not a TIR loop
        full = S.pset(32, "PAT_ALL")
        one = S.pset(32, "PAT_VL1")
        lo = S.vmuls(S.vld(S_ub[r, 0], "NORM"), T.float32(SCALE), full)
        hi = S.vmuls(S.vld(S_ub[r, VL], "NORM"), T.float32(SCALE), full)
        S.vsts(S_scaled[r, 0], lo, full, "NORM_B32")
        S.vsts(S_scaled[r, VL], hi, full, "NORM_B32")
        S.vsts(m_ub[r], S.vcmax(S.vmax(lo, hi, full), full), one, "ONEPT_B32")

    @T.prim_func
    def main(
        Q: T.Tensor((blocks * ROWS, BC), "float32"),
        O: T.Tensor((blocks * ROWS,), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            S_ub = T.alloc_shared((ROWS, BC), "float32")
            S_scaled = T.alloc_shared((ROWS, BC), "float32")
            m_ub = T.alloc_shared((ROWS,), "float32")

            T.copy(Q[bx * ROWS : (bx + 1) * ROWS, 0:BC], S_ub)

            with T.SimdVF():
                for it in range(iters):
                    if unroll == 1:
                        for r in range(ROWS):
                            row_max(r, S_ub, S_scaled, m_ub)
                    elif unroll == 2:
                        for r in range(0, ROWS, 2):
                            row_max(r, S_ub, S_scaled, m_ub)
                            row_max(r + 1, S_ub, S_scaled, m_ub)
                    else:
                        for r in range(0, ROWS, 4):
                            row_max(r, S_ub, S_scaled, m_ub)
                            row_max(r + 1, S_ub, S_scaled, m_ub)
                            row_max(r + 2, S_ub, S_scaled, m_ub)
                            row_max(r + 3, S_ub, S_scaled, m_ub)

            T.copy(m_ub, O[bx * ROWS : (bx + 1) * ROWS])

    return main


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unrolls", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--iters", type=int, default=1024, help="repeat the 64-row reduction this many times per block")
    ap.add_argument("--blocks", type=int, default=32, help="AIV blocks to launch")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeat", type=int, default=50)
    ap.add_argument("--no-perf", action="store_true")
    args = ap.parse_args()

    assert torch.npu.is_available(), "No usable Ascend NPU (check CANN env + torch_npu)."

    torch.manual_seed(42)
    q = torch.randn(args.blocks * ROWS, BC, dtype=torch.float32, device="npu")
    ref = (q.view(args.blocks, ROWS, BC) * SCALE).amax(dim=-1)  # [blocks, ROWS]

    results = {}
    for unroll in args.unrolls:
        kernel = tilelang.compile(build(unroll, args.iters, args.blocks), target="ascend", out_idx=-1)
        o = kernel(q)
        torch.npu.synchronize()

        got = o.view(args.blocks, ROWS)
        exact = torch.equal(got, ref)
        max_diff = (got - ref).abs().max().item()
        assert exact or max_diff < 1e-6, f"unroll={unroll}: mismatch vs torch.amax, max|diff|={max_diff}"
        print(f"unroll={unroll}: correctness {'bitwise identical' if exact else f'max|diff|={max_diff:.2e}'}")

        if args.no_perf:
            continue

        prof = do_bench(lambda: kernel(q), backend="msprof_detail", _n_warmup=args.warmup, _n_repeat=args.repeat)
        us = prof.dur_us
        ns_per_row = us * 1000.0 / (args.iters * ROWS)
        results[unroll] = (us, ns_per_row, prof)
        print(f"           {us:10.2f} us total   {ns_per_row:7.3f} ns/row   aiv_vec={prof.aiv_vec * 100:.1f}%")

    if len(results) > 1:
        print("\n--- unroll scaling (baseline = unroll 1) ---")
        base_us, base_ns, _ = results[args.unrolls[0]]
        for unroll, (us, ns, prof) in results.items():
            print(
                f"  unroll={unroll}: {base_us / us:5.3f}x   "
                f"{ns:7.3f} ns/row   delta_vs_u1 {ns - base_ns:+7.3f} ns/row"
            )
        print(
            "\nnote: ns/row is wall time divided by (iters * 64 rows); blocks run in parallel.\n"
            "Measured on 950RP: unroll=1 is FASTEST (4.34 ns/row), unroll=2 ~2.1x slower,\n"
            "unroll=4 ~1.8x slower, all with aiv_vec >= 99.5%. Cross-lane reduce latency is\n"
            "therefore NOT the limiter here, and manual unrolling hurts -- which is also why\n"
            "the full FlashAttention A/B at S=65536 came out 1.0000x (see ../result.txt).\n"
            "The reason unroll=2 is slower than unroll=4 (non-monotonic) is NOT explained by\n"
            "register pressure and remains unverified without device assembly."
        )


if __name__ == "__main__":
    main()
