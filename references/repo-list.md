# 昇腾算子检索仓库清单

按优先级排序；每条记录仓库、位置、覆盖哪类算子。

## 1. CANN 官方算子仓库（第一优先，主力）

| 仓库 | 位置 | 覆盖算子族 |
|---|---|---|
| ops-transformer | gitcode.com/cann/ops-transformer（hiascend.com 文档、atomgit 镜像） | Attention（FIA/QuantFlashAttn/KvQuantSparseFlashAttention/LightningIndexer）、Norm+RoPE（NormRopeConcat/QkvRmsNormRopeCache/und_gen）、MoE（MoeGatingTopK/GroupedMatmulSwigluQuantV2/V3/FinalizeRouting）、FFN（aclnnFFN）、Indexer（IndexerQuantCache） |
| ops-nn | gitcode.com/cann/ops-nn | Norm（RmsNorm/AddRmsNorm/GemmaRmsNorm）、Matmul（MatMulV3/QuantMatmulV5/GroupedMatmulV3/V5）、Quant（DynamicMxQuantV3/AntiMxQuant/Quantize）、Activation（Swiglu/GeGlu/ClippedSwiglu）、Embedding/GatherV2、ScaledMaskedSoftmaxV2 |
| ops-math | gitcode.com/cann/ops-math | Cast、Add 等基础算子 |
| cann-ops-adv | gitee.com/ascend/cann-ops-adv | ScaledMaskedSoftmaxV2 等进阶算子 |

## 2. 生态模板/编译链

| 仓库 | 位置 | 用途 |
|---|---|---|
| CATLASS | gitcode.com/cann/catlass、atomgit.com/cann/catlass | GEMM/Grouped GEMM/MXFP8/MXFP4 模板、EVG Epilogue（GEMM+Sigmoid/Bias 组合） |
| vLLM-Ascend | github.com/vllm-project/vllm-ascend | 真实 @triton.jit Kernel（reject_sample、split_qkv_rmsnorm_rope、minimax_qknorm_rope_cache、msa index score）、fused MoE、量化方法（W8A8MXFP8/MXFP4）、YaRN rotary |
| Triton-Ascend | github.com/triton-lang/triton-ascend、github.com/Ascend/triton-ascend | Fused Softmax、triton_dot_2_Bias GEMM+Bias 示例、tl.dot 能力/精度约束 |
| TileLang / TileKernels | github.com/deepseek-ai/TileKernels（tilelang 写） | 融合 QDQ（per_token_cast_and_cast_back）、Norm+Quant、SwiGLU+Quant、MoE TopK；Ascend 后端（950，arch35） |
| DeepGEMM-Ascend | github.com/deepseek-ai/DeepGEMM-Ascend | BF16/FP8/FP4 GEMM、MegaMoE、MQA Logits（C++，非 TileLang） |
| FlashMLA | github.com/deepseek-ai/FlashMLA | 稀疏注意力（950 sparse；dense MHA 仅 CUDA） |
| DeepSelect | github.com/deepseek-ai/DeepSelect | TopK（Ascend BF16） |
| PyPTO / pypto-lib | github.com/hw-native-sys/pypto、pypto-lib | markov_head.py（两 SPMD 阶段）、编程模型/编译产物检查 |

## 3. 交叉验证用

| 仓库 | 用途 |
|---|---|
| op-plugin（github.com/Ascend/op-plugin） | torch_npu 接口产品矩阵、算子测试 |
| sglang（github.com/sgl-project/sglang） | MoE/MXFP8 落地案例佐证 A5 可用性 |
| llama.cpp CANN 后端（github.com/ggerganov/llama.cpp） | aclnnClippedSwiglu 实际调用与 910B 通过记录 |
| omni-npu（gitee omniai/omni-npu） | YaRN Scaling RoPE 实现 |

## 检索方法提示
- gitcode.com 若 WebFetch 被拦，用 WebSearch + atomgit 镜像 + github raw 交叉确认。
- hiascend.com 部分页面有 WAF，只拿 WebSearch 摘要时标注"待直读"。
- 记录每条候选的：仓库 + 分支/Commit + 具体路径 + 真实接口名 + 芯片/版本 + 证据层级。
