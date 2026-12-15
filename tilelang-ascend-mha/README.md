# 最简单的 TileLang DSL MHA 示例（Ascend 950 / 950RP）

| 文件 | 内容 | 引擎 |
|---|---|---|
| `mha.py` | 最简 naive MHA：单 `@T.prim_func`，纯 SIMT + UB，scores 全量物化 | Vector (SIMT) |
| `core.py` | FlashAttention 前向内核骨架：Cube GEMM + SIMD online-softmax + NZ 打包（含 `softmax_unroll` 展开开关） | Cube + Vector (SIMD) |
| `ab_bench.py` | `softmax_unroll` 1 vs 2 的正确性 + ABBA 实测脚本 | — |
| `micro_softmax.py` | 纯 AIV 微内核：摘掉 GEMM，只测 `scale + vcmax` 归约链的 ILP | Vector (SIMD) |

## mha.py

一个单文件的 TileLang 非 causal Multi-Head Attention 前向内核：

```text
O = softmax(Q @ K^T / sqrt(D)) @ V
```

特点（以简单为先，不追求性能）：

- 固定 shape：`B=1, H=2, S=64, D=64`；Q/K/V/O 是 `[B*H, S, D]` 行主序展平后的一维张量（长度 `B*H*S*D = 8192`）。
- Q/K/V 为 bfloat16，全部数学运算与输出 O 为 float32。
- **纯 TileLang DSL**：只有一个 `@T.prim_func`，只用 SIMT（`T.SimtVF`）+ UB（`T.alloc_shared`）+ `T.Parallel`；没有 C++、手写 AscendC 或 Cube/L1/L0 调优。
- 每个 block 负责一个 `(batch, head)`，用 64 个 SIMT 线程，线程 `i` 独立负责 query 行 `i` 的完整 softmax 流程，无任何归约竞争。
- scores 全量物化在 UB 中，**不是 FlashAttention**；不支持 causal mask、dropout、GQA、变长序列或其他 shape。
- 写法对齐官方 Ascend 示例（`examples/ascend/example_vecadd.py`、`example_rmsnorm.py`）。

## 环境要求

需要带 Ascend 950 后端（`dav-3510`）的 TileLang 主线版本 + CANN（含 `bisheng`）+ PyTorch + `torch_npu`。旧版 PyPI `tilelang` 可能不含 Ascend 950 后端，此时从源码安装：

```bash
git clone https://github.com/tile-ai/tilelang.git
cd tilelang
git submodule update --init --recursive
USE_ASCEND=ON USE_CUDA=OFF python -m pip install -v .
```

参考 [TileLang Ascend 950 后端文档](https://github.com/tile-ai/tilelang/blob/main/tilelang/ascend/README.md)。

## 运行

```bash
git clone https://github.com/zhangwenhao91/notes.git
cd notes/tilelang-ascend-mha

# 按你的 CANN 安装路径加载环境，例如：
# source /usr/local/Ascend/cann/set_env.sh
export TILELANG_DEFAULT_TARGET=ascend
export ASCEND_NPU_ARCH=dav-3510

python mha.py
```

成功输出形如：

```text
Compiling TileLang MHA (B=1, H=2, S=64, D=64) ...
PASS: TileLang MHA matches the PyTorch FP32 reference.
max abs diff = 1.xxe-06, output shape = (1, 2, 64, 64), dtype = torch.float32
```

脚本自带独立的 PyTorch FP32 参考实现和 `torch.testing.assert_close` 校验（rtol/atol = 2e-2，为 BF16 输入留足余量），无需额外依赖或测试框架。

## 内核结构

`mha.py` 的 `build_mha()` 返回一个 `@T.prim_func`，主体如下：

1. `T.Kernel(B*H)`：每 block 一个 head；`T.copy` 把该 head 的 Q/K/V 从 GM 搬入 UB。
2. `T.SimtVF(threads=64)`：`for i in T.Parallel(S)` 让线程 `i` 独占第 `i` 行：
   - 串行 `d` 循环算 `scores[i, :] = Q[i,:] @ K.T`（FP32 累加），写回 UB，顺便归约 `row_max`；
   - `exp(score - row_max)` 并归约 `row_sum`；
   - 除以 `row_sum` 得到概率，原地写回 UB；
   - 串行 `j` 循环算 `O[i, :] = P[i,:] @ V`。
3. `T.copy` 把 O 从 UB 写回 GM。

编译器会自动插入 GM→UB→Vector→GM 的流水线同步（`asc_sync_notify/wait`）和线程屏障（`asc_syncthreads`）。

## core.py —— 从 tilelang-asc FlashAttention 简化出的最小内核

来源：[yangsichan/tilelang-asc `examples/ascend/flash_attention/core.py`](https://github.com/yangsichan/tilelang-asc/blob/main/examples/ascend/flash_attention/core.py)。
保留完整算法骨架，删掉与理解无关的分支：

**保留（核心）**

- 两个 Cube GEMM：`T.gemm(Q, Kᵀ) -> S`、`T.gemm(P, V) -> O_partial`（L1/L0A/L0B/L0C，NT 布局约定）
- `T.SimdVF` 手写 online-softmax：行 max 归约 → `expdif` 指数 → 行和归约 → `alpha = exp(m_old - m_new)` rescale（`O = O*alpha + O_partial`）→ 最后除以 `l` 归一化
- 概率直接以 **NZ 紧凑布局** 写入 UB（`make_ascend_compact_nz_layout` + `vsstb` 打包 bf16），第二个 GEMM 免 ND→NZ 转换
- KV tile 流水：`T.Pipelined(..., num_stages=2)` + `T.annotate_buffer_versions` 多缓冲

**删除（简化点）**

- `manual_schedule` 的 `T.Stage` 手工流水线整条路径
- LSE 输出（`return_lse` 与重复的 `main_with_lse` prim_func）
- BF16/FP16 输出 cast 路径（`finalize_cast` / `T.view` 字节别名），固定 FP32 输出
- `FwdTiling` 可配置 dataclass、`max_relative_error` 工具函数
- 全部 `latency=...` 性能提示（仅保留 `num_stages` 一个参数）
- 参数固定：`BR = BC = 128`、`D = 128`、单头 `[q_len, D]`（batch/head 由调用方 reshape）

用法（环境要求同上）：

```bash
python core.py   # S=256, D=128，自动与 torch.nn.functional.scaled_dot_product_attention 比对
```

或在代码中调用：

```python
from core import flash_attention_fwd
kernel = tilelang.compile(flash_attention_fwd(q_len, kv_len), target="ascend", out_idx=-1)
o = kernel(q, k, v)  # bf16 [S,128] → fp32 [S,128]
```

注意：每 block 处理 128 行 query，要求 `q_len % 128 == 0`、`kv_len % 128 == 0`；`num_blocks` 默认等于 M tile 数（950 每 die 32 个 vector core，超出时可显式传参）。

## ab_bench.py —— 实测 softmax 展开步长的性能差

`core.py` 里 `flash_attention_fwd(..., softmax_unroll=2)` 是**唯一**的可比变量：softmax 的 SIMD 循环每轮处理 2 行（默认）还是 1 行。其余全部相同——数学、pipeline 深度、buffer 版本数、指令总数。

已在本机用 `tilelang.lower` 核对两个变体的生成码（**静态条数不同，动态执行条数完全一致**）：

| 指令 | u=1（循环 64 次） | u=2（循环 32 次） | 动态总量 |
|---|---|---|---|
| `vcmax`（跨 lane 归约） | 每轮 1 | 每轮 2 | 64 vs 64 |
| `vmuls` | 每轮 2 | 每轮 4 | 128 vs 128 |
| `vexpdif` | 每轮 2（+1 次 alpha） | 每轮 4（+1 次 alpha） | 129 vs 129 |
| `vsstb`（NZ 打包） | 每轮 1 | 每轮 2 | 64 vs 64 |
| `__simd_vf__` / `mmad` | 5 / 2 | 5 / 2 | 同构 |

所以差异只可能来自"同一基本块里有几条独立的长延迟归约链"（ILP），不是工作量。

在 950RP 上跑（默认 `msprof` 后端，只取设备内核时间；5 轮 ABBA 交替以抵消漂移）：

```bash
cd notes/tilelang-ascend-mha
python ab_bench.py                       # S=2048,4096,8192
python ab_bench.py --shapes 4096 --rounds 7
python ab_bench.py --backend event       # 换成 hardware event 计时对比
python ab_bench.py --no-perf             # 只查正确性

# 64K：persistent 风格 + 看 AIC/AIV 占比
python ab_bench.py --shapes 65536 --num-blocks 32 --detail --rounds 5
python ab_bench.py --shapes 65536 --num-blocks 32 --skip-ref   # 若 SDPA 在 64K 物化 S² 导致 OOM
```

**64K 实测确认（`result.txt`）**：`unroll=1` 16748.25 µs vs `unroll=2` 16747.96 µs，delta +0.29 µs（0.00%），输出 bitwise identical，**131.3 TFLOPS**；`mad=65.9%`、`aiv_vec=63.6%`。与上述预期一致。

**一个比 unroll 重要得多的遗留问题**：上游 tilelang-asc 同算法 MHA（S=4096, D=128）报告 **320 TFLOPS**，而本简化版在 64K 只有 **131 TFLOPS（约 2.4 倍差距）**。`mad` 仅 66% 说明 Cube 远未喂饱，性能损失更可能来自简化时删掉的**调度契约**而非算法本身：

- `T.SimdVF(latency=...)` 延迟提示（AutoSchedule 用它估算 SIMD 段代价，删掉会让调度失真）
- `num_stages`：本版用 2，上游 tilelang-asc 默认 **3**
- `unit_flag_ctrl=3`（tile-ai 版 `core_mha.py` 在 GEMM/`dual_copy` 上用于保护 L0C 就绪与复用）
- 64K 下 `num_blocks=32` 每 block 16 个 M tile 的循环结构，也不同于上游"一 block 一 tile"

**后续若要提升性能，正确方向是逐项把这三样加回来单独 A/B（配合 `--detail` 看 `mad` 是否上升），而不是继续调 softmax 展开。**


**真正该看的是 `--detail` 输出的 AIC/AIV 占比**：

- `mad`（Cube 矩阵单元利用率）接近 100% → 内核是 **Cube 瓶颈**，softmax 的 ILP 改进被完全掩盖，**任何 softmax 改动端到端都测不出来**，这不是实验做错，而是硬件 ceiling。
- `aiv_vec` 占比高、`mad` 不满 → Vector 有话语权，步长差异才可能显现。

若确认是 Cube 瓶颈却仍想验证 ILP 机制本身，正确做法是**单独测 softmax 微内核**（去掉 GEMM，只保留 SIMD 的 scale + `vcmax` 归约），在那个隔离环境里步长 1 vs 2 的差异才会直接暴露。需要的话可以加一个 `micro_softmax.py` 做这件事。

## micro_softmax.py —— 纯 AIV 微内核，量化 vcmax 延迟

### 实测结论（来自 950RP，见仓库根目录 `result.txt`）

64K FlashAttention 上 `softmax_unroll` 1 vs 2 的结果是 **1.0000x（+0.29 µs，0.00%）**，且两版输出 **bitwise identical**。`--detail` 显示 `mad=65.9%`、`aiv_vec=63.6%`——**Cube 和 Vector 都只有约 65% 利用率，谁都没打满**，说明瓶颈在 Cube↔Vector 之间的数据依赖与同步，AIV 的空闲是在等数据/等 flag，不是在等 `vcmax` 算完。在 AIV 内部加 ILP 因此改变不了端到端时间。

`micro_softmax.py` 用来把这件事隔离验证：**摘掉全部 Cube GEMM**，只保留 softmax 的 `scale → vcmax` 归约链，让 `vcmax` 的延迟无处可藏。

### 微内核设计（为什么这样设计）

- **不含 `T.dual_copy`**（它需要 Cube 侧工作，纯 Vector 内核不能用），GM↔UB 一律 `T.copy`，对齐官方 `example_vecadd.py` 的纯 Vector 写法
- **S_ub 只从 GM 加载一次、之后不再修改**，重复 `iters` 次归约——避免 GM 带宽成为新瓶颈，同时每次迭代数值相同、结果可校验
- scaled 值写回**独立的 `S_scaled`**（与真实内核相同的 store 压力，但不污染输入）
- 用 `row_max` 宏内联展开代替手写 `s00/s01/s10/s11`（`T.macro` 是卫生宏，自动把 `lo/hi` 重命名为 `lo_1/hi_1`，不会重复定义），保证 unroll 1/2/4 共用同一份指令模板、严格单变量
- 正确性用 `torch.amax` 校验（fp32 精确 max，应当 **bitwise 一致**）

已用 `tilelang.lower` 验证三个变体（`mmad=0` 证明无 Cube 工作）：

| unroll | 外层 iters × 内层行循环 | 每轮 vcmax | 动态归约总量 |
|---|---|---|---|
| 1 | N × 64 | 1 | 64N |
| 2 | N × 32 | 2 | 64N |
| 4 | N × 16 | 4 | 64N |

### 运行与解读

```bash
python micro_softmax.py                      # unroll 1/2/4，iters=1024，blocks=32
python micro_softmax.py --iters 4096 --repeat 30
python micro_softmax.py --unrolls 1 2 --no-perf
```

输出每个 unroll 的总耗时、`ns/row`（= 总耗时 ÷ (iters × 64 行)，blocks 并行）、`aiv_vec` 利用率，以及相对 unroll=1 的加速比。

### 实测结果（950RP，完整日志见 `../result.txt`）

| unroll | ns/row（iters=1024） | ns/row（iters=4096） | aiv_vec | 相对 u1 |
|---|---|---|---|---|
| **1** | **4.359** | **4.338** | 99.5–99.9% | **最快** |
| 2 | 9.188 | 9.166 | 99.8–99.9% | **慢 2.11×** |
| 4 | 7.671 | 7.649 | 99.7–99.9% | 慢 1.76× |

三个变体输出全部 **bitwise identical**；两组 iters 的 `ns/row` 几乎完全一致，测量稳定。

**结论（实测，非推测）：**

1. **`vcmax` 的跨 lane 归约延迟不是瓶颈**——三个变体 `aiv_vec` 都 ≥99.5%，发射槽始终满。若归约延迟受限，unroll=1 的利用率应明显低于 unroll=2，事实相反。
2. **在 950RP 上，softmax 循环手动展开有害**：纯 AIV 环境下 unroll=2 慢 2.11 倍、unroll=4 慢 1.76 倍。因此 `core.py` 的 `softmax_unroll` **默认已改为 1**。
3. 完整 FlashAttention 中两版打平（1.0000x）的原因是：微内核已证明展开只会更慢、不可能更快，所以完整内核里它的负面影响被流水线掩盖——**不是"ILP 收益被掩盖"，方向不要搞反**。

**未解释现象（如实记录，不下结论）**：耗时非单调，`u1(4.34) < u4(7.65) < u2(9.17)`，unroll=2 比 unroll=4 更慢。这排除了"寄存器压力/溢出"这一最直觉解释（否则 u4 应最慢）。归约单元争用、编译器对特定循环体的调度、`ONEPT` 相邻单点写冲突、指令 Cache 对齐等都有可能，但本机 `bisheng` 因 glibc `__float128` 问题无法完成设备编译，拿不到汇编/cycle 级证据，故**这些仅为假设，不作为结论**。如需定位，可对微内核做消融（去掉 `S_scaled` 写回 / 改 `ONEPT` 为整写 / 只留归约），看哪个变体让差异消失。




脚本会输出：

1. 两个变体各自对 `torch.nn.functional.scaled_dot_product_attention` 的最大相对误差；
2. **u1 与 u2 输出是否 bitwise 相同**（应当相同，用来证明改动没影响数学）；
3. 每 shape 的 med/min 微秒、TFLOPS，以及 `unroll=2` 相对 `unroll=1` 的加速比与波动范围。

> 注意：`vcmax` 的实际延迟取决于硬件，本机无 NPU 无法估；步长 4 也能 lower，可自行加 `UNROLL == 4` 分支再测（预期收益递减、寄存器压力上升）。

## 验证状态（重要）

- ✅ `mha.py` 已在 TileLang main（Ascend 后端）通过 `tilelang.lower(func, target="ascend")` 验证前端，并人工审查生成的 AscendC（`__launch_bounds__(64)`、无分支屏障、BF16→FP32、`expf` 正确出现）。
- ✅ `core.py` 同样通过 `tilelang.lower`：生成 `__mix__(1, 2)` 单 kernel（1 Cube + 2 Vector），5 段 `__simd_vf__` 内联函数（init/clear/softmax/accumulate/finalize）、`mmad` GEMM 与 `vsstb` NZ 打包均出现，`asc_sync_notify/wait` 覆盖 MTE1/MTE2/M/FIX pipe 的流水同步。
- ❌ **未在 950RP 上做设备端编译/运行**：准备该示例的开发机没有 NPU；本机 `bisheng` 工具链与主机 glibc 头文件（`bits/floatn.h` 的 `__float128`）不兼容，导致连官方 `example_vecadd.py` 示例也无法走完设备编译，该报错与内核代码无关，请忽略。
- 若在你的 950RP 机器上运行报 DSL API 不匹配（TileLang 版本差异），请对照 [官方 Ascend flash_attention 示例](https://github.com/tile-ai/tilelang/tree/main/examples/ascend/flash_attention) 微调；追求性能请直接使用官方的 Cube+Vector FlashAttention 实现。
