---
name: ascend-op-adaptation
description: 昇腾算子融合适配（调研 + UT 验证）。给定一份算子代码（PyTorch 数学参考 reference.py 或 profiling 定位到的高耗时算子）：①查找昇腾(Ascend A3=910C / A5=950)是否已有对应的融合算子实现或比较接近的实现，重点对齐计算公式、量化方式、dtype/物化舍入、支持的 shape/Mask，并标注候选在目标 CANN 版本和芯片上是否支持；②有候选时写对拍 UT 验证精度（cosine≥0.999999 / relative L2≤0.002）。可只查不验、只验不查、或查+验一起。
---

# 昇腾算子融合适配（调研 + UT）

## 分诊（先判断用户要哪个）
- 用户只问"有没有融合实现 / 查一下 / 适配矩阵" → 走 **Phase 1（调研）**，产出候选矩阵后停下，问用户是否继续"验"。
- 用户已给候选接口，或问"写个 UT / 验证精度 / 对拍" → 跳过 Phase 1，直接走 **Phase 2（UT）**。
- 用户说"查完顺便验一下" → 先 Phase 1 再 Phase 2。

---

# Phase 1：调研

## 1.1 前置：锁定目标环境（必做）
1. 目标芯片：A3=910C（DAV_2201，无 FP8/MXFP8/MXFP4）/ A5=950PR/950DT（DAV_3510，有 FP8）
2. 目标 CANN 版本：9.0 / 9.1 / 9.2 / 商用版
3. 记进结论——"支持"是相对目标版本的。

## 1.2 判定规范（证据分级）
| 分级 | 判定标准 |
|---|---|
| 完整融合 | 有可定位的昇腾设备 Kernel，覆盖 Reference 全部操作+物化语义，芯片支持有证据 |
| 局部融合 | 真实设备 Kernel，但只覆盖部分链路，或 shape/精度/Mask 不匹配 |
| 相近候选 | 存在但规格/语义不等价（如 FP8 GEMM、SwiGLU） |
| 多Kernel程序 | 一个 DSL/Python 调用编排多个设备任务，未融合为单 Kernel |
| 分步接口 | 独立 Cast/Add/GEMM/Sigmoid 等基础算子，只能证明可分步 |
| 暂未找到 | 检索后无足够证据 |

**严格规则**：`@triton.jit` / `@pl.jit` / `fused_` 前缀 / 一个函数内调多算子，均不足以证明单设备 Kernel 融合。

## 1.3 检索顺序
CANN(ops-transformer / ops-nn / ops-math) → CATLASS → vLLM-Ascend → Triton-Ascend → TileLang/TileKernels → DeepGEMM-Ascend/FlashMLA/DeepSelect → PyPTO
（完整仓库清单见 references/repo-list.md）

## 1.4 芯片 / 量化格式 / 版本（查 references）
- 芯片命名与 FP8 能力 → references/chip-matrix.md
- 量化格式对照（MXFP8/NVFP4/MXFP4/FP8）→ references/quant-formats.md
- **版本包支持矩阵** → references/version-matrix.md（每个候选查"从哪个版本支持 + 目标芯片 + 目标版本能否调"；三分离：源码开源 ≠ 版本包含 ≠ 芯片可跑）

## 1.5 逐算子 9 项检查
1. 公式（每步算术/Reduction 轴/顺序/缩放/激活）
2. 输入输出（个数/Shape/布局/dtype/是否就地）
3. 计算精度（GEMM 累积 dtype、是否 TF32/HF32）
4. 物化舍入（BF16/FP16/FP8 在哪步舍入）
5. 量化（格式/block 粒度/scale/amax/编码解码次序）
6. Mask/索引（因果/固定窗/稀疏块/分页/TopK tie-break）
7. 目标平台（A3/A5 产品矩阵）
8. Kernel 边界（哪些计算同一次 launch）
9. 版本/产品矩阵（哪个版本支持、目标版本能否调）

## 1.6 关系标注
- `→` = 顺序拼接（缺一不可），如 `npu_dynamic_mx_quant → npu_quant_matmul`
- `/` = 备选（任选其一），如 `aclnnRmsNorm / TileKernels Norm`

## 1.7 输出：17 列矩阵
模板见 references/matrix-template.md。每算子一行，候选接口额外标"目标环境可用性"（✅支持 / ❌需升版本 / ⚠️待核实）。

---

# Phase 2：UT 验证

## 2.1 前置：探活（写 UT 前必做）
```python
import torch_npu
print(hasattr(torch_npu, 'npu_xxx'))   # 接口在不在
help(torch_npu.npu_xxx)                # 签名对不对（版本不同签名会变）
```

## 2.2 三段式框架
```python
def xxx_golden(inputs):      # golden：数学 Reference 精确复现，CPU+FP64
def xxx_candidate(inputs):   # candidate：昇腾真实算子（torch_npu/aclnn）
def cosine_l2(cand, gold):   # 对拍：cosine + relative L2
    a = cand.detach().cpu().reshape(-1).double()   # A5 无 float64，先 .cpu()
    b = gold.detach().cpu().reshape(-1).double()
    cos = (a @ b) / (a.norm() * b.norm())
    l2 = (a - b).norm() / b.norm()
    return cos.item(), l2.item()
```

## 2.3 量化点精确复现（golden 最关键）
| 格式 | 精确复现手段 | 不许 |
|---|---|---|
| E8M0 scale | 位运算 `(exp << 23)` | log2/ceil 近似 |
| E4M3 舍入 | `x.to(torch.float8_e4m3fn)` | 手写近似 |
| E2M1 阶梯 | 阈值表 `where(mag>5,6,...)` | 除法/round |

## 2.4 scale 布局（头号坑）
量化接口返回的 scale 常需转置/打包才喂得进 GEMM。已实测 MXFP8：act=[M,K/64,2]、weight=[K/64,N,2]、dtype float8_e8m0fnu、group_sizes=[1,1,32]。完整签名见 references/verified-api.md。

## 2.5 对拍门槛
cosine ≥ 0.999999 且 relative L2 ≤ 0.002；NaN/Inf 失败；全零基准查绝对误差；FP64 算指标。

## 2.6 QDQ 自检（量化算子必加）
GEMM 前先 decode scale 回 FP32 比 max_abs，分离"量化误差"和"GEMM 累加误差"。

## 2.7 用例设计
1. 生产形状（从 model_shapes 反推真实 N/K，如 QKV [32,35200,7168]）
2. 边界向量（量化中点/饱和±448/小值/±0/尾块 padding/全零块）

## 2.8 常见坑
scale 布局不对 / A5 无 float64（先 .cpu()）/ 原地修改（先 .clone()）/ 尾块 padding / 输出 dtype / 照抄旧签名。

---

## references（7 个）
repo-list.md · quant-formats.md · chip-matrix.md · version-matrix.md · matrix-template.md · ut-guide.md · verified-api.md
