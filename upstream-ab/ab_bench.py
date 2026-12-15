"""A/B the softmax loop stride on the UNMODIFIED upstream tilelang-asc core.py.

    core_s2.py = byte-exact upstream core.py (stride 2, as shipped)
    core_s1.py = same file with ONLY the two softmax loops changed to stride 1

`git diff --no-index core_s2.py core_s1.py` shows exactly 2 hunks (+2/-28
lines); everything else -- FwdTiling(num_stages=3), every SimdVF(latency=...)
hint, buffer versions, out_dtype, pipeline structure -- is upstream's own
code, untouched. This is the control for "was it something our simplified
core.py broke?".

Upstream example_mha.py settings are reused: bf16 in / fp32 out, fast-math on,
num_blocks defaulting to one M-tile per block.

    python ab_bench.py                              # S=4096 (upstream example shape)
    python ab_bench.py --shapes 4096,65536 --num-blocks 32 --rounds 5
    python ab_bench.py --detail                     # + AIC/AIV pipe utilization
    python ab_bench.py --no-perf                    # correctness only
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

import core_s1
import core_s2

D = 128
PASS_CONFIGS = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}


def build(mod, seq_len, num_blocks, want_ref):
    func = mod.flash_attention_fwd(seq_len, seq_len, head_dim=D, out_dtype="float32", num_blocks=num_blocks)
    kernel = tilelang.compile(func, target="ascend", out_idx=-1, pass_configs=PASS_CONFIGS)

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
        rel = mod.max_relative_error(out.cpu().float(), ref.cpu())
        del ref

    def run():
        return kernel(q, k, v)

    return run, out, rel


def measure(run, backend, warmup, repeat):
    res = do_bench(run, backend=backend, _n_warmup=warmup, _n_repeat=repeat)
    if backend == "msprof_detail":
        return res.dur_us, res
    return res * 1000.0, None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shapes", default="4096", help="comma-separated seq lens, e.g. 4096,65536")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--backend", default="msprof", choices=["msprof", "msprof_detail", "event", "wall"])
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--repeat", type=int, default=100)
    ap.add_argument("--num-blocks", type=int, default=None, help="default upstream: one M-tile per block (S/128)")
    ap.add_argument("--skip-ref", action="store_true", help="skip SDPA reference at large S")
    ap.add_argument("--detail", action="store_true", help="print AIC/AIV utilization (implies msprof_detail)")
    ap.add_argument("--no-perf", action="store_true")
    args = ap.parse_args()

    if args.detail:
        args.backend = "msprof_detail"
    assert torch.npu.is_available(), "No usable Ascend NPU (check CANN env + torch_npu)."

    for seq_len in [int(x) for x in args.shapes.split(",")]:
        blocks = args.num_blocks if args.num_blocks is not None else seq_len // 128
        print(f"\n===== upstream core.py, S={seq_len}, D={D}, blocks={blocks}: stride 1 vs 2 =====")
        run1, out1, rel1 = build(core_s1, seq_len, args.num_blocks, not args.skip_ref)
        run2, out2, rel2 = build(core_s2, seq_len, args.num_blocks, not args.skip_ref)

        same = torch.equal(out1, out2)
        diff = (out1.float() - out2.float()).abs().max().item()
        if args.skip_ref:
            print("  accuracy vs SDPA : skipped")
        else:
            print(f"  accuracy vs SDPA : stride=1 rel={rel1:.4%}   stride=2 rel={rel2:.4%}")
        print(f"  s1 vs s2 outputs : {'bitwise identical (same math)' if same else f'max|diff|={diff:.3e}'}")
        del out1, out2

        if args.no_perf:
            continue

        t1, t2 = [], []
        for r in range(args.rounds):
            if r % 2 == 0:
                u2, p2 = measure(run2, args.backend, args.warmup, args.repeat)
                u1, p1 = measure(run1, args.backend, args.warmup, args.repeat)
            else:
                u1, p1 = measure(run1, args.backend, args.warmup, args.repeat)
                u2, p2 = measure(run2, args.backend, args.warmup, args.repeat)
            t1.append(u1)
            t2.append(u2)
            if args.detail and r == args.rounds - 1:
                print(f"  [last round] s1 {p1}")
                print(f"  [last round] s2 {p2}")

        flops = 4.0 * seq_len * seq_len * D
        m1, m2 = statistics.median(t1), statistics.median(t2)
        print(f"  timing us (backend={args.backend}, {args.rounds} ABBA rounds):")
        print(f"    stride=1 : median {m1:11.2f}  min {min(t1):11.2f}   TFLOPS(med) {flops / m1 / 1e6:7.1f}")
        print(f"    stride=2 : median {m2:11.2f}  min {min(t2):11.2f}   TFLOPS(med) {flops / m2 / 1e6:7.1f}")
        print(f"    delta    : {m1 - m2:+11.2f} us   stride=2 speedup {m1 / m2:.4f}x   {m1 / m2 * 100 - 100:+.2f}%")
        print(f"    spread   : s1 {min(t1):.1f}..{max(t1):.1f} us   s2 {min(t2):.1f}..{max(t2):.1f} us")


if __name__ == "__main__":
    main()
