# 量化格式对照表

四种格式元素可能相同（都用 E2M1/E4M3），但 **scale 格式和块大小不同**，绝不能混为一谈。

| 格式 | 元素 | scale | 块大小 | 谁家的 | Ascend 支持 |
|---|---|---|---|---|---|
| **MXFP8** | E4M3 | E8M0 | 1×32 | OCP MX | ✅ A5（已验证） |
| **FP8** | E4M3/E5M2 | 无块 scale | 元素级 | IEEE/通用 | ✅ A5（Cast） |
| **MXFP4** | E2M1 | E8M0 | 1×32 | OCP MX | ✅ A5 |
| **NVFP4** | E2M1 | E4M3 | 1×16 | NVIDIA Blackwell | ❌（B卡基线） |

## 各格式的量化算法（对拍 golden 必须精确复现）

### MXFP8（qdq_mxfp8）
```
amax_b = max(|x_b|, amax_min=1e-4)
scale_b = ceil_pow2(amax_b / 448)          # E8M0，位运算
q_b = RNE_E4M3(x_b / scale_b)               # torch.float8_e4m3fn
deq_b = FP32(q_b) * scale_b
```

### FP8（qdq_fp8）
```
u = clip(FP32(x), -448, 448)
q = RNE_E4M3(u)                             # 无块 scale
deq = FP32(q)
```

### NVFP4（qdq_nvfp4，B卡基线）
```
amax_b = max(|x_b|)
scale_b = max(1/512, RNE_E4M3(amax_b / 6))  # E4M3 scale
q_b = RNE_E2M1(x_b / scale_b)               # E2M1 阶梯 {0,0.5,1,1.5,2,3,4,6}
deq_b = FP32(q_b) * scale_b
```

## 关键口径
- **NVFP4 只作 NVIDIA B卡 baseline**：Ascend 侧 GEMM 目标 FP8，不要求复刻 NVFP4；A5 的 MXFP4(UE8M0) ≠ NVFP4(E4M3 1×16)。
- **MXFP8 1×32 是 Reference 配方，不强制 Ascend FP8 沿用**——Ascend 的 FP8 格式/Scale 粒度由实现方定义。
- **量化点舍入必须逐 bit 精确**：E8M0 用位运算、E4M3 用 torch.float8_e4m3fn、E2M1 用阈值表，不许手写近似。
- **QDQ 融合 ≠ 量化 GEMM**：TileKernels 的 fused QDQ 是"量化后立即反量化"的误差模拟（原地改写），不产出 GEMM 可消费的 packed 张量。
