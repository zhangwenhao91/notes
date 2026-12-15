# Ascend 950 FlashAttention 中，为什么用 `ROWS + 1`？

读 [core.py](./core.py) 时，先看 `softmax` 里的 `dst_nz_ptr`。这里多出的 1 是 NZ 布局的填充。它让相邻列块的起点多错开 32 B，使一次 `vsstb` 的 8 个写入块分散到 8 个不同的 Bank Group。实际参与计算的行数仍为 `ROWS`。

## 1. 沿着 P 的写入路径读代码

以下行号对应 [TileLang-Asc 上游源码的固定版本](https://github.com/yangsichan/tilelang-asc/blob/9fdeccde6be267beed100867ef7ce890b3597535/examples/ascend/flash_attention/core.py#L107-L110)。

```python
# 第 368 行，预留带 padding 的 UB 空间
P_nz_ub = T.alloc_shared((ROWS + 1, BC), dtype)

# 第 107–110 行，声明写入区域并构造可更新的指针
dst_nz_ptr = S.make_ubuf_ptr(
    T.access_ptr(P_nz_ub[0, 0], "w", ROWS + 1, BC),
    "bfloat16",
)

# 第 162–175 行，两次 vsstb 都使用这个步长参数
T.int32(((ROWS + 1) << 16) | 1)

# 第 186 行，只搬运有效行
T.dual_copy(P_nz_ub[0:ROWS, 0:BC], P_shared[0:BR, 0:BC])
```

关键在 [`vsstb` 的步长](https://github.com/yangsichan/tilelang-asc/blob/9fdeccde6be267beed100867ef7ce890b3597535/examples/ascend/flash_attention/core.py#L162-L186)。只扩大 `access_ptr` 的范围不会改变写入地址。分配空间、指针覆盖范围和实际写入步长需要一致。

[`S.vsstb` 的接口说明](https://github.com/yangsichan/tilelang-asc/blob/9fdeccde6be267beed100867ef7ce890b3597535/tilelang/ascend/language/simd.py#L500-L510)指出它按 32 B 块分散写入。这里每个 BF16 占 2 B，每块容纳 16 个元素。一个 `bfloat16x128` 向量正好拆成 8 块。

把 128 列按每 16 列一组来理解，NZ 的物理布局可以写成 `[8, ROWS + 1, 16]`。每个列块末尾留出一个 32 B 的空位。

```text
低地址 → [列块 0 的 ROWS 个有效块][空 32 B][列块 1 的 ROWS 个有效块][空 32 B] … 
          ↑                                  ↑
          同一次散写的第 0 块                 第 1 块
```

因此相邻写入块的起始地址相差 `(ROWS + 1) × 32 B`。说“多一行”指的是 8 个空位合计占一整行的容量，空位分布在各个列块末尾。

## 2. 官方地址编码如何决定 Bank Group

[Ascend C《避免 Bank 冲突（NPU 架构版本 3510）》](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_3510.html)适用于 Ascend 950PR 和 950DT。文档开头直接给出了 UB 地址编码。

```text
UB_ADDR[17:0] = {BANK_DEPTH[8:0], BANK[0], BG[2:0], BANK_WIDTH[4:0]}
```

| UB 字节地址位 | 对应含义 | 提取方法 |
|---|---|---|
| 17–9 | Bank 内行号 | `addr >> 9` |
| 8 | 组内 Bank 编号 | `(addr >> 8) & 1` |
| 7–5 | Bank Group 编号 | `(addr >> 5) & 7` |
| 4–0 | 32 B 内的字节偏移 | `addr & 31` |

UB 有 8 个 Bank Group，每组 2 个 Bank。**同一组每拍最多完成一次写入**，所以即便两次写入命中组内不同的 Bank，仍可能发生写写冲突。分析这条散写时，直接看地址的第 7–5 位即可。

## 3. 手算一次散写

设 `BR = 128`，则 `ROWS = BR // 2 = 64`。令 `A` 为本次散写的起始字节地址，`s` 为以 32 B 为单位的列块间距，`i` 为 0 到 7 的写入块编号。由官方位编码可得

```python
addr_i = A + i * s * 32
bg_i = ((A >> 5) + i * s) % 8
```

取 `A = 0` 便于对照。其他起始地址会让组号整体循环平移，冲突情况不变。

| i | s = 64 的地址 | BG | s = 65 的地址 | BG |
|---:|---:|---:|---:|---:|
| 0 | 0x0000 | 0 | 0x0000 | 0 |
| 1 | 0x0800 | 0 | 0x0820 | 1 |
| 2 | 0x1000 | 0 | 0x1040 | 2 |
| 3 | 0x1800 | 0 | 0x1860 | 3 |
| 4 | 0x2000 | 0 | 0x2080 | 4 |
| 5 | 0x2800 | 0 | 0x28A0 | 5 |
| 6 | 0x3000 | 0 | 0x30C0 | 6 |
| 7 | 0x3800 | 0 | 0x38E0 | 7 |

- **不填充**时，`64 % 8 = 0`，每跨 2048 B 都回到同一组。
- **填充一行**后，`65 % 8 = 1`，每跨 2080 B 就前进一组，8 次写入恰好覆盖所有组。

这个例子中，P 缓冲区从 16 KiB 增至 16.25 KiB。多用 256 B，就能消除这 8 个块之间的同组写冲突。

## 4. 换一个分块大小，还要加 1 吗？

对 8 个等步长的 32 B 写入块，能覆盖的组数为 `8 / gcd(s, 8)`。奇数步长可以覆盖全部 8 组。若原步长已经是奇数，再加 1 反而会减少覆盖的组数。例如步长从 65 变成 66，组号依次为 `0, 2, 4, 6, 0, 2, 4, 6`。

这个推导只说明一次散写内部的地址分布。它不能直接给出指令周期或整个 FlashAttention 的加速比。实际收益还要结合其他访存和流水线，在目标芯片上测量。
