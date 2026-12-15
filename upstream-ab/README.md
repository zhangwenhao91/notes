# 用上游原版 core.py 验证 softmax 循环步长

独立的 A/B 验证，与 `tilelang-ascend-mha/` 下的简化版**无关**——目的是排除"结论是被删减版带偏的"这一可能。

## 两个文件的关系

- **`core_s2.py`**：[yangsichan/tilelang-asc 上游 core.py](https://github.com/yangsichan/tilelang-asc/blob/main/examples/ascend/flash_attention/core.py) 的**字节级原文**（20719 字节），stride 2，作为控制组
- **`core_s1.py`**：同一文件，**只把 softmax 的两处 `for r in range(0, ROWS, 2)` 改成 `range(0, ROWS, 1)` 并删去 `r+1` 那半**，作为实验组

```bash
git diff --no-index core_s2.py core_s1.py   # 只有 2 个 hunk（+2/-28 行）
```

上游的 `FwdTiling(num_stages=3)`、所有 `SimdVF(latency=...)` 提示、buffer 版本、manual/LSE 分支、out_dtype 全部保持原样，**未做任何删减**。A/B 脚本沿用上游 `example_mha.py` 的设置：bf16 输入、fp32 输出、fast-math、每 block 一个 M tile。

## 已做的本机验证

两个变体都通过 `tilelang.lower`，且动态指令总量一致（仅 ILP 结构不同）：

| 变体 | softmax 循环 | 每轮 vcmax / vmuls / vsstb |
|---|---|---|
| `core_s1`（步长 1） | 64 / 64 | 1 / 2 / 1 |
| `core_s2`（步长 2，上游原样） | 32 / 32 | 2 / 4 / 2 |

`mmad=2`、`__simd_vf__=5` 两版同构。

## 上机运行

```bash
cd notes/upstream-ab
source <你的CANN路径>/set_env.sh
export TILELANG_DEFAULT_TARGET=ascend ASCEND_NPU_ARCH=dav-3510

python ab_bench.py --no-perf                              # 先查正确性（两版应 bitwise 一致）
python ab_bench.py                                        # S=4096（上游 example 的 shape），5 轮 ABBA
python ab_bench.py --shapes 4096,65536 --num-blocks 32 --detail --rounds 5 --warmup 5 --repeat 10
python ab_bench.py --shapes 65536 --num-blocks 32 --skip-ref   # 64K 若 SDPA 物化 S² 导致 OOM
```

输出：两版各自对 `torch SDPA` 的最大相对误差、**s1/s2 输出是否 bitwise 相同**、med/min 微秒、TFLOPS、步长 2 的加速比与波动范围；`--detail` 额外打印 `mad` / `aiv_vec` 利用率（判断瓶颈在 Cube 还是 Vector）。

> 参照：此前简化版在 950RP 上测得——完整内核 64K 两版 1.0000x；纯 AIV 微内核 unroll=1 最快（4.34 ns/row）、unroll=2 慢 2.11×、unroll=4 慢 1.76×。本次用上游原版复测，用于确认该结论是否在内核复杂度无关的情况下依然成立。
