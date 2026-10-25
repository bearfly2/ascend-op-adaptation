# 昇腾算子 UT 编写指南（完整版）

> 详见项目里两份实战脚本：`test_mxfp8_qdq.py`（QDQ 层）、`test_linear_mxfp8.py`（GEMM 层）。下面是方法论摘要。

## 核心思想
所有数值 UT 都是同一套路：**golden（数学 Reference 精确复现）↔ candidate（昇腾真实算子）→ cosine+L2 对拍**。关键：golden 和 candidate 必须跑同一个数学语义。

## Golden 怎么写
- 从 Reference 源码**原样抄数学逻辑**，不改算法。
- 量化点舍入逐 bit 精确（E8M0 位运算 / E4M3 torch 类型 / E2M1 阈值表）。
- golden 在 CPU + FP64 跑（Reference 的 `@kernel` 检查 `is_cuda`，CPU 数学回归要绕过该检查；A5 又无 float64）。

## Candidate 怎么写
- 调昇腾原生接口（torch_npu / TileKernels / DeepGEMM）。
- 三条铁律：① 落地前 `help()` 确认签名 ② scale 布局是头号坑 ③ 输出 dtype 对齐 golden。

## QDQ 自检（分离误差）
GEMM 前先 decode scale 回 FP32 比 max_abs，把"量化误差"和"GEMM 累加误差"分层定位。

## 用例设计
- 生产形状（从 model_shapes 反推）+ 边界向量（中点/饱和/小值/±0/尾块/全零）。

## 从零写一个新算子 UT 的 8 步
1. 读 Reference 源码，抄公式，标出量化点/物化边界
2. 写 golden（CPU+FP64，量化点精确）
3. 找候选接口（torch_npu/aclnn），`help()` 确认签名
4. 写 candidate（注意 scale 布局、dtype、原地修改）
5. 加 QDQ 自检（涉及量化时）
6. 写对拍（cosine + L2，FP64 + .cpu()）
7. 写用例（生产形状 + 边界向量）
8. 跑 + 报告（cos/l2 + 差异定位 + 结论）
