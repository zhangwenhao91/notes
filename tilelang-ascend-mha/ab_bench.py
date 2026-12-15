"""A/B the softmax SIMD unroll (softmax_unroll=1 vs 2) on Ascend 950.

core.py's softmax loop is the ONLY difference between the two kernels: 1 row
per iteration vs 2 rows. Same math, same instruction totals, same pipeline
stages and buffer versions -- only how many independent cross-lane (vcmax)
chains stay live per loop body changes.

Measured outcome on 950RP (see ../result.txt): 1.0000x at S=65536 with
bitwise-identical outputs, and the pure-AIV micro kernel shows unroll=1 is
actually the FASTEST variant. core.py therefore defaults to softmax_unroll=1;
this script is kept so the comparison can be re-run on other parts.

Correctness first (both variants vs torch SDPA, plus u1 vs u2 output identity),
then alternating ABBA timing rounds on the already-compiled kernels.

Large S notes (e.g. --shapes 65536):
  * absolute us delta scales with S^2, but the RATIO should stay roughly
    constant -- unrolling hides latency, it does not remove work. Do not
    expect a larger speedup factor just because S grew.
  * default num_blocks == S/128 (512 at 64K). Pass --num-blocks 32 for a
    persistent, one-M-tile-per-core-per-iteration style launch.
  * use --skip-ref if torch SDPA falls back to a math path that materializes
    the S x S scores (can OOM at 64K). u1-vs-u2 identity still runs regardless.
  * --detail prints AIC/AIV pipe utilization, which tells you whether the
    kernel is Cube-bound (mad high) or Vector-bound (aiv_vec high). If mad is
    ~100%, softmax ILP cannot matter and a small delta is expected.

    python ab_bench.py                                  # S=2048,4096,8192
    python ab_bench.py --shapes 65536 --num-blocks 32 --detail --rounds 5
    python ab_bench.py --shapes 65536 --num-blocks 32 --skip-ref
    python ab_bench.py --shapes 4096 --rounds 7 --backend event
    python ab_bench.py --no-perf                        # correctness only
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


def _empty_cache():
    # torch_npu.empty_cache exists on some releases only; do not require it
    fn = getattr(getattr(torch, "npu", None), "empty_cache", None)
    if fn is not None:
        fn()


def build(seq_len, unroll, num_blocks, want_ref):
    kernel = tilelang.compile(
        flash_attention_fwd(seq_len, seq_len, num_blocks=num_blocks, softmax_unroll=unroll),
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

    rel = None
    if want_ref:
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.unsqueeze(0).unsqueeze(0), k.unsqueeze(0).unsqueeze(0), v.unsqueeze(0).unsqueeze(0)
        ).squeeze(0).float()
        rel = ((out - ref).abs().max() / ref.abs().max()).item()
        del ref
        _empty_cache()

    def run():
        return kernel(q, k, v)

    return run, out, rel


def measure(run, backend, warmup, repeat):
    res = do_bench(run, backend=backend, _n_warmup=warmup, _n_repeat=repeat)
    if backend == "msprof_detail":
        return res.dur_us, res  # (us, KernelProfile)
    return res * 1000.0, None  # ms -> us


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shapes", default="2048,4096,8192", help="comma-separated seq lens (q_len == kv_len), e.g. 65536")
    ap.add_argument("--rounds", type=int, default=5, help="ABBA timing rounds per shape")
    ap.add_argument("--backend", default="msprof", choices=["msprof", "msprof_detail", "event", "wall"])
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--repeat", type=int, default=100)
    ap.add_argument("--num-blocks", type=int, default=None, help="launch grid; default S/128. Try 32 for persistent style at 64K")
    ap.add_argument("--skip-ref", action="store_true", help="skip torch SDPA reference (avoid S x S materialization at large S)")
    ap.add_argument("--detail", action="store_true", help="print AIC/AIV pipe utilization per round (implies msprof_detail)")
    ap.add_argument("--no-perf", action="store_true", help="correctness only")
    args = ap.parse_args()

    if args.detail:
        args.backend = "msprof_detail"
    assert torch.npu.is_available(), "No usable Ascend NPU (check CANN env + torch_npu)."

    for seq_len in [int(x) for x in args.shapes.split(",")]:
        blocks = args.num_blocks if args.num_blocks is not None else seq_len // 128
        print(f"\n===== S={seq_len}, D={D}, blocks={blocks}: softmax_unroll 1 vs 2 =====")
        run1, out1, rel1 = build(seq_len, 1, args.num_blocks, not args.skip_ref)
        run2, out2, rel2 = build(seq_len, 2, args.num_blocks, not args.skip_ref)

        same = torch.equal(out1, out2)
        diff = (out1.float() - out2.float()).abs().max().item()
        if args.skip_ref:
            print("  accuracy vs SDPA : skipped (--skip-ref)")
        else:
            print(f"  accuracy vs SDPA : unroll=1 rel={rel1:.4%}   unroll=2 rel={rel2:.4%}")
        print(f"  u1 vs u2 outputs : {'bitwise identical (same math)' if same else f'max|diff|={diff:.3e}'}")
        del out1, out2
        _empty_cache()

        if args.no_perf:
            continue

        t1, t2, prof1, prof2 = [], [], None, None
        for r in range(args.rounds):
            if r % 2 == 0:
                u2, p2 = measure(run2, args.backend, args.warmup, args.repeat)
                u1, p1 = measure(run1, args.backend, args.warmup, args.repeat)
            else:
                u1, p1 = measure(run1, args.backend, args.warmup, args.repeat)
                u2, p2 = measure(run2, args.backend, args.warmup, args.repeat)
            t1.append(u1)
            t2.append(u2)
            prof1, prof2 = p1, p2
            if args.detail and r == args.rounds - 1:
                print(f"  [last round] u1 {prof1}")
                print(f"  [last round] u2 {prof2}")

        flops = 4.0 * seq_len * seq_len * D
        m1, m2 = statistics.median(t1), statistics.median(t2)
        print(f"  timing us (backend={args.backend}, {args.rounds} ABBA rounds):")
        print(f"    unroll=1 : median {m1:11.2f}  min {min(t1):11.2f}   TFLOPS(med) {flops / m1 / 1e6:7.1f}")
        print(f"    unroll=2 : median {m2:11.2f}  min {min(t2):11.2f}   TFLOPS(med) {flops / m2 / 1e6:7.1f}")
        print(f"    delta    : {m1 - m2:+11.2f} us   unroll=2 speedup {m1 / m2:.4f}x   {m1 / m2 * 100 - 100:+.2f}%")
        print(f"    spread   : u1 {min(t1):.1f}..{max(t1):.1f} us   u2 {min(t2):.1f}..{max(t2):.1f} us")


if __name__ == "__main__":
    main()
