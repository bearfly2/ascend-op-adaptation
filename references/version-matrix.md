# CANN 版本包支持矩阵（累积踩坑清单）

> 用途：调研时，每个候选接口除了查"算子存在"，还要查"目标 CANN 版本是否支持"。下表累积每次踩到的版本坑，查到新的就往里加。

## 已踩到的版本坑

| 候选接口 | 坑 | 目标环境结论 |
|---|---|---|
| QuantFlashAttn / quant_mode=6（FP8） | **9.1.0 不支持**（quant_flash_attn 需更高版本） | 9.1.0 上不能用作 window_attention/dense_attention 候选，需升版本或换 FIA |
| aclnnGemmaRmsNorm | 官方矩阵仅 A2/A3，**950 不支持** | A5 上不能用，改用 aclnnRmsNorm + 1+γ 预处理 |
| aclnnEmbedding | master README 标 950√/A3×（版本相关） | 按目标版本核实；A3 用 GatherV2 兜底 |
| aclnnDynamicMxQuantV3 | 950 支持、A3 不支持 | A3 上 FP8 量化走软件模拟 |

## 查询方法（每次调研都做）

1. **算子文档末尾的"支持的产品型号/版本"章节**：hiascend/gitcode 的算子 .md 末尾。
2. **目标版本的算子清单**：`op_api_list.md`（带版本号路径）。
3. **950 支持清单**：`ascend950_op_list.md`。
4. **版本新增/变更**：release note、CHANGELOG。
5. **最终探活**（最可靠，写 UT 前必做）：
   ```python
   import torch_npu
   print(hasattr(torch_npu, 'npu_xxx'))   # 接口在不在
   help(torch_npu.npu_xxx)                # 签名对不对（不同版本签名会变）
   ```

## 版本门槛的常见原因
- **950 是较新芯片**：社区版 CANN 从 9.1/9.2 才开始支持 950，FP8/MXFP8 相关功能可能 9.2+ 才完整。
- **新算子/新功能**：如 QuantFlashAttn 的 FP8 模式、WeightNzV3 等，随版本逐步加入。
- **产品矩阵差异**：同一算子在不同芯片（A2/A3/950）的支持矩阵不同。

## 记录约定
每条候选记四样：① 候选接口名 ② 最低支持 CANN 版本 ③ 目标芯片是否在矩阵 ④ 目标部署版本能否调（✅/❌/⚠️）。没查到的标 ⚠️，不要默认"支持"。
