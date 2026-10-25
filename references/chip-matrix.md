# 芯片命名与架构对照

## 命名映射（易错，务必先确认）

| 用户侧叫法 | CANN 官方产品名 | 芯片 | 架构 |
|---|---|---|---|
| A3 | Atlas A3 训练/推理系列 | **Ascend 910C** | DAV_2201 / arch22 |
| A5 | Ascend 950PR/950DT | **Ascend 950** | DAV_3510 / arch35 |
| （不在范围） | Atlas A2 训练/推理系列 | 910B | DAV_2201 / arch22 |

- **910B = Atlas A2**（不是 A3）；**A3 = 910C**。早期调研曾把 A3 误当成 910B，务必用 `npu-smi` 确认 soc_version（910C = `Ascend910_93xx`）。
- 910C 是"两个 910B die 封装"，与 910B 同 DAV_2201 架构，CANN 算子支持基本一致；真正的差异在 2201(910B/C) vs 3510(950) 代际之间。

## 硬件能力（决定 FP8 类算子的可行性）

| 能力 | 910B / 910C（A2/A3） | 950（A5） |
|---|---|---|
| FP8/MXFP8/MXFP4 CUBE | ❌ 无 | ✅ 有 |
| FP8 Cast（FLOAT8_E4M3FN） | ❌ 无 | ✅ 有 |
| BF16/FP16/INT8 | ✅ | ✅ |
| INT4 | ✅ | ✅ |

## 推论（调研时直接用）

1. 所有 **FP8/MXFP8/MXFP4 量化 GEMM 和量化接口**（linear_mxfp8、qdq_mxfp8、qdq_fp8、DynamicMxQuantV3、QuantMatmulV5 等）**只在 A5(950) 上可用**，A3 只能软件模拟或 INT8/BF16。
2. **NVFP4 是 B卡基线**，A3/A5 都不要求复刻，Ascend 走 FP8。
3. A3 上的 BF16/FP16/INT8 算子（Norm/RoPE/SwiGLU/GEMM/Attention）基本都能跑，但 FP8 类要跳过或标"需 A5"。

## 验证口径
- "源码存在"（gitcode 开源）≠ "目标 CANN 版本包含" ≠ "目标芯片可编译" ≠ "实测通过"，四者分开记录。
- 每个算子按 A3/A5 分别核实产品矩阵，不要因某平台编译配置存在就认定验证通过。
