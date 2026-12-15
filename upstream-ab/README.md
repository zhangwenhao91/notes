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

## 实测结果（950RP，完整日志见 `../results.txt`）

| Shape | stride=1 | stride=2（上游原样） | 差异 | 输出 |
|---|---|---|---|---|
| S=4096 | 54.36 µs | 54.20 µs | **stride=2 快 +0.30%** | bitwise 一致 |
| S=4096（detail） | 54.60 µs | 54.42 µs | stride=2 快 +0.33% | — |
| S=65536 | 11738.78 µs | 11781.93 µs | **stride=1 快 +0.37%** | bitwise 一致 |

- 两个 shape 的优劣**方向相反**，且幅度都在 ±0.4% 以内。
- 64K 时 stride=1 的持续优势真实可信（s1 最大 11768.4 < s2 最小 11769.9，区间不重叠）；4096 的 0.16 µs 差异在噪声内（spread 重叠）。
- 64K 占比：`mad` s1=93.9% / s2=92.8%，`aiv_vec` 均 90.9%。

### 修正后的结论

1. 纯 AIV 微内核中展开更慢（unroll=2 慢 2.11×）这一点成立，但**不能外推到完整内核**。
2. 真实 FlashAttention 中，**步长的端到端影响 <0.5%，方向随 shape 变化，没有一致最优**。`core.py` 保持不展开是合理默认，但理由是"展开没有可测收益"，**不是"展开有害"**。
3. 两版输出始终 bitwise identical，数学等价。

### 比步长重要得多的发现

| 版本（64K） | TFLOPS | mad |
|---|---|---|
| 上游原版（stride=1） | **187.3** | **93.9%** |
| 删减版 `core.py` | 131.3 | 65.9% |

**上游比删减版快约 43%，`mad` 从 66% 升到 94%。** 说明删减版丢掉的调度配置（`num_stages` 2→3、各段 `SimdVF(latency=…)` 提示、以及 tile-ai 版的 `unit_flag_ctrl`）才是性能损失主因，与步长无关。

**后续真正该做的**：在删减版 `core.py` 上逐项恢复 `num_stages=3`、各段 `latency=` 提示做 A/B，用 `--detail` 观察 `mad` 是否从 66% 向 94% 靠拢——这比调 softmax 展开有意义得多。

