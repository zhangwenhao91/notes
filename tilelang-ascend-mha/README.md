# 最简单的 TileLang DSL MHA 示例（Ascend 950 / 950RP）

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

## 验证状态（重要）

- ✅ 已在 TileLang main（Ascend 后端）通过 `tilelang.lower(func, target="ascend")` 验证前端：PrimFunc 构建、布局推断、SIMT lowering 均通过，并人工审查了生成的 AscendC（`__launch_bounds__(64)`、无分支屏障、BF16→FP32 转换、`expf` 正确出现）。
- ❌ **未在 950RP 上做设备端编译/运行**：准备该示例的开发机没有 NPU；本机 `bisheng` 工具链与主机 glibc 头文件（`bits/floatn.h` 的 `__float128`）不兼容，导致连官方 `example_vecadd.py` 示例也无法走完设备编译，该报错与内核代码无关，请忽略。
- 若在你的 950RP 机器上运行报 DSL API 不匹配（TileLang 版本差异），请对照 [官方 Ascend flash_attention 示例](https://github.com/tile-ai/tilelang/tree/main/examples/ascend/flash_attention) 微调；追求性能请直接使用官方的 Cube+Vector FlashAttention 实现。
