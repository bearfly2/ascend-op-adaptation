# 已验证的昇腾接口签名（可直接复用）

> 来源：A5(950DT) 上实测通过的 MXFP8 验证（linear_mxfp8 生产形状 cosine 0.9999999998、qdq_mxfp8 逐点一致 max_abs=0）。复用这些算子（dense_ffn/context_kv/shared_expert 的 MXFP8 投影）时直接照抄，不用再踩 scale 布局的坑。

## MXFP8 量化 QDQ（qdq_mxfp8 的昇腾实现）
```python
import torch_npu
# 在线量化（E4M3 + E8M0，1×32）
xq, xscale = torch_npu.npu_dynamic_mx_quant(
    x, dst_type=torch.float8_e4m3fn, block_size=32, scale_alg=1)
# 反量化（scale 解码）
# xscale 是 E8M0 位模式，解码成 FP32 后乘
```

## MXFP8 量化 GEMM（linear_mxfp8 的昇腾实现，两步）
```python
import torch_npu
# ① 两侧量化
xq, xscale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn, block_size=32, scale_alg=1)
wq, wscale = torch_npu.npu_dynamic_mx_quant(W, dst_type=torch.float8_e4m3fn, block_size=32, scale_alg=1)
# ② scale 布局转换
e8m0 = torch.float8_e8m0fnu
xscale_mx = xscale.view(e8m0)                 # [M, K/64, 2]
wscale_mx = wscale.view(e8m0).transpose(0, 1) # [N, K/64, 2] → [K/64, N, 2]
# ③ 量化 GEMM
out = torch_npu.npu_quant_matmul(
    xq, wq.t(), wscale_mx, pertoken_scale=xscale_mx,
    scale_dtype=e8m0, pertoken_scale_dtype=e8m0, group_sizes=[1,1,32])
```

## 实测数值（A5/950DT，生产形状）
| 用例 | M×N×K | cosine | L2 |
|---|---|---|---|
| qkv_prod | 32×35200×7168 | 0.9999999994 | 3.5e-5 |
| oproj_prod | 32×7168×24576 | 0.9999999997 | 2.3e-5 |
| ffn_gateup | 32×40960×7168 | 0.9999999994 | 3.4e-5 |
| moe_gateup | 32×10240×7168 | 0.9999999996 | 2.8e-5 |
| moe_fc2 | 32×7168×5120 | 0.9999999996 | 2.8e-5 |

结论：FP8 MMA 累加误差不随 K 放大（大 K=24576 也正常）；QDQ 逐点一致（max_abs=0）。

## 注意
- 参数名/签名随 CANN 版本变，复用前仍 `help()` 确认一次。
- 这是"随机数据 + 生产形状"的数学层验证，真实 checkpoint 权重的离线量化/Scale 存储格式尚未对拍。
