"""A/B the softmax SIMD unroll (softmax_unroll=1 vs 2) on Ascend 950.

core.py's softmax loop is the ONLY difference between the two kernels: 2 rows
per iteration (default) vs 1 row. Same math, same instruction totals, same
pipeline stages and buffer versions -- only how many independent cross-lane
(vcmax) chains stay live per loop body changes.

Correctness first (both variants vs torch SDPA, plus u1 vs u2 output identity),
then alternating ABBA timing rounds on the already-compiled kernels. Default
timing is device-only msprof kernel time (isolates the kernel from host launch
overhead); --backend event gives hardware-event timing instead.

    python ab_bench.py                       # S=2048,4096,8192, msprof, 5 rounds
    python ab_bench.py --shapes 4096 --rounds 7
    python ab_bench.py --backend event
    python ab_bench.py --no-perf             # correctness only
"""

import argparse
import statistics

import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

import tilelang
from tilelang.profiler import do_bench

from core import flash_attention_fwd

D = 128
PASS_CONFIGS = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}


def build(seq_len, unroll):
    kernel = tilelang.compile(
        flash_attention_fwd(seq_len, seq_len, softmax_unroll=unroll),
        target="ascend",
        out_idx=-1,
        pass_configs=PASS_CONFIGS,
    )
    torch.manual_seed(42)
    q = torch.randn(seq_len, D, dtype=torch.bfloat16, device="npu")
    k = torch.randn(seq_len, D, dtype=torch.bfloat16, device="npu")
    v = torch.randn(seq_len, D, dtype=torch.bfloat16, device="npu")
    out = kernel(q, k, v)
    torch.npu.synchronize()
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.unsqueeze(0).unsqueeze(0), k.unsqueeze(0).unsqueeze(0), v.unsqueeze(0).unsqueeze(0)
    ).squeeze(0).float()
    rel = ((out - ref).abs().max() / ref.abs().max()).item()

    def run():
        return kernel(q, k, v)

    return run, out, rel


def measure(run, backend, warmup, repeat):
    # do_bench returns milliseconds for "msprof" / "event" backends
    return do_bench(run, backend=backend, _n_warmup=warmup, _n_repeat=repeat) * 1000.0  # -> us


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shapes", default="2048,4096,8192", help="comma-separated seq lens (q_len == kv_len)")
    ap.add_argument("--rounds", type=int, default=5, help="ABBA timing rounds per shape")
    ap.add_argument("--backend", default="msprof", choices=["msprof", "event", "wall"])
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--repeat", type=int, default=100)
    ap.add_argument("--no-perf", action="store_true", help="correctness only")
    args = ap.parse_args()

    assert torch.npu.is_available(), "No usable Ascend NPU (check CANN env + torch_npu)."

    for seq_len in [int(x) for x in args.shapes.split(",")]:
        print(f"\n===== S={seq_len}, D={D}: softmax_unroll 1 vs 2 =====")
        run1, out1, rel1 = build(seq_len, 1)
        run2, out2, rel2 = build(seq_len, 2)

        same = torch.equal(out1, out2)
        diff = (out1.float() - out2.float()).abs().max().item()
        print(f"  accuracy vs SDPA : unroll=1 rel={rel1:.4%}   unroll=2 rel={rel2:.4%}")
        print(f"  u1 vs u2 outputs : {'bitwise identical (same math)' if same else f'max|diff|={diff:.3e}'}")

        if args.no_perf:
            continue

        t1, t2 = [], []
        for r in range(args.rounds):
            if r % 2 == 0:
                t2.append(measure(run2, args.backend, args.warmup, args.repeat))
                t1.append(measure(run1, args.backend, args.warmup, args.repeat))
            else:
                t1.append(measure(run1, args.backend, args.warmup, args.repeat))
                t2.append(measure(run2, args.backend, args.warmup, args.repeat))

        flops = 4.0 * seq_len * seq_len * D
        m1, m2 = statistics.median(t1), statistics.median(t2)
        print(f"  timing us (backend={args.backend}, {args.rounds} ABBA rounds):")
        print(f"    unroll=1 : median {m1:9.2f}  min {min(t1):9.2f}   TFLOPS(med) {flops / m1 / 1e6:7.1f}")
        print(f"    unroll=2 : median {m2:9.2f}  min {min(t2):9.2f}   TFLOPS(med) {flops / m2 / 1e6:7.1f}")
        print(f"    unroll=2 speedup : {m1 / m2:.3f}x median   {m1 / m2 * 100 - 100:+.2f}%")
        print(f"    spread   : u1 {min(t1):.1f}..{max(t1):.1f} us   u2 {min(t2):.1f}..{max(t2):.1f} us")


if __name__ == "__main__":
    main()
