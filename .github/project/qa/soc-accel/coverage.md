# 厂商覆盖率 · Cortex-M F1 = CMSIS-NN（生成件，不要手改）

> 由 `.github/project/qa/soc-accel/coverage_note_gate.py` 从 `src/kernel/matrix.yml` /
> `include/infinfer/runtime/backend.h` / `src/backend/*.c` / `cases.json` 生成；
> `--check` 逐字节比对（`ci.sh` 每轮跑），手写的第二份清单过不了。
> 面：**cmsis-nn**（本表的 `C` 只对这个面成立；另一个面是同一份脚本的另一张表）。

`C = 被厂商接管的格数 / 模型热点格数`，按 case 计算。`capability` 指 `backend.h` 的能力
接缝，`row` 指 kernel row，`reference` 指回到仓内参考实现。**两条读数规则**：
①能力必须 dtype 一致且守卫在出厂构建里是开的；②`C` 按格的**种类**计数、不按时间加权，
所以 `C=1/11` 可以同时是 `S=2.02`——两者必须并排读。

**厂商 kernel row 在出厂构建里是关的**：`src/kernel/vendor/register.c` 的表受 `ARM_NN_ENABLE_F32` + `INFR_WITH_CMSIS_NN` 保护，而 `cmsis-nn` 只设 `INFR_WITH_CMSIS_NN`——行只在某些构建里存在，表里把它们记成 `row(..., not live)` 且不计入 `C`。

| case | dtype | hot cells | covered | C | 逐格 |
|---|---|---|---|---|---|
| detector | fp32 | 10 | 0 | 0/10 | conv2d=reference, dwconv2d=reference, fc=reference(capability infr_backend_fc_dot_f32, guard off), max_pool2d=reference, concat=reference, resize=reference, softmax=reference, slice=reference, nms=reference, sigmoid=reference |
| detector_i8 | int8 | 9 | 3 | 3/9 | conv2d=capability, dwconv2d=capability, fc=capability, max_pool2d=reference, concat=reference, resize=reference, softmax=reference, slice=reference, sigmoid=reference |
| k2_conv_micro | fp32 | 2 | 0 | 0/2 | conv2d=reference, relu=reference |
| hello_i8 | int8 | 2 | 1 | 1/2 | fc=capability, relu=reference |
| minimind | fp32 | 6 | 0 | 0/6 | fc=reference(capability infr_backend_fc_dot_f32, guard off), rope=reference, attention=reference, rms_norm=reference, silu=reference, softmax=reference |
| kvdecode | fp32 | 2 | 0 | 0/2 | attention_cache=reference, rope=reference |
| k2_i8_conv | int8 | 1 | 1 | 1/1 | conv2d=capability |
| detector_tflite | int8 | 11 | 1 | 1/11 | conv2d=capability, concat=reference, activation=reference, mul=reference(row: fp16/none:todo/fp32/none:done/int8/tensor:todo, not live for int8), slice=reference, pad=reference, softmax=reference, add=reference(row: fp16/none:todo/fp32/none:done/int8/tensor:na, not live for int8), max_pool2d=reference, sub=reference(na), resize=reference |
| minimindnano | fp32 | 6 | 0 | 0/6 | fc=reference(capability infr_backend_fc_dot_f32, guard off), rms_norm=reference, rope=reference, add=reference(row: fp16/none:todo/fp32/none:done/int8/tensor:na, not live for fp32), mul=reference(row: fp16/none:todo/fp32/none:done/int8/tensor:todo, not live for fp32), attention=reference |

## 每一格为什么是它（cmsis-nn）

| 模型格 | 机制 | 依据 |
|---|---|---|
| conv2d (int8) | capability `infr_backend_conv2d_i8` | `conv2d.cpp`，守卫 `INFR_WITH_CMSIS_NN`：live |
| dwconv2d (int8) | capability `infr_backend_conv2d_i8` | `conv2d.cpp (grouped, G-390)`，守卫 `INFR_WITH_CMSIS_NN`：live |
| fc (fp32) | capability `infr_backend_fc_dot_f32` | `graph_exec.cpp`，守卫 `ARM_NN_ENABLE_F32 + INFR_WITH_CMSIS_NN`：**off**（守卫的宏不在 option 的 defines 里） |
| fc (int8) | capability `infr_backend_fc_i8` | `graph_exec.cpp`，守卫 `INFR_WITH_CMSIS_NN`：live |
| add | kernel row | 矩阵：fp16/none:todo/fp32/none:done/int8/tensor:na |
| div | kernel row | 矩阵：na |
| leaky_relu | kernel row | 矩阵：na |
| lut | kernel row | 矩阵：na |
| maximum | kernel row | 矩阵：na |
| minimum | kernel row | 矩阵：na |
| mul | kernel row | 矩阵：fp16/none:todo/fp32/none:done/int8/tensor:todo |
| sub | kernel row | 矩阵：na |

`na` 不是缺口：卷积与 `fc` 没有 kernel row 是**结构性**的（签名不带形状，G-387/G-389），
它们的工作在能力接缝上；表里 `capability` 那一行才是它们的答案。

# 厂商覆盖率 · SoC F1 = XNNPACK（生成件，不要手改）

> 由 `.github/project/qa/soc-accel/coverage_note_gate.py` 从 `src/kernel/matrix.yml` /
> `include/infinfer/runtime/backend.h` / `src/backend/*.c` / `cases.json` 生成；
> `--check` 逐字节比对（`ci.sh` 每轮跑），手写的第二份清单过不了。
> 面：**xnnpack**（本表的 `C` 只对这个面成立；另一个面是同一份脚本的另一张表）。

`C = 被厂商接管的格数 / 模型热点格数`，按 case 计算。`capability` 指 `backend.h` 的能力
接缝，`row` 指 kernel row，`reference` 指回到仓内参考实现。**两条读数规则**：
①能力必须 dtype 一致且守卫在出厂构建里是开的；②`C` 按格的**种类**计数、不按时间加权，
所以 `C=1/11` 可以同时是 `S=2.02`——两者必须并排读。

**厂商 kernel row 在出厂构建里是关的**：`src/kernel/vendor/register.c` 的表受 `ARM_NN_ENABLE_F32` + `INFR_WITH_CMSIS_NN` 保护，而 `xnnpack` 只设 `INFR_WITH_XNNPACK`——行只在某些构建里存在，表里把它们记成 `row(..., not live)` 且不计入 `C`。

| case | dtype | hot cells | covered | C | 逐格 |
|---|---|---|---|---|---|
| detector | fp32 | 10 | 2 | 2/10 | conv2d=capability, dwconv2d=capability, fc=reference(row: fp16/none:na/fp32/none:na/int16/tensor:na/int8/tensor:na, not live for fp32), max_pool2d=reference, concat=reference, resize=reference, softmax=reference, slice=reference, nms=reference, sigmoid=reference |
| detector_i8 | int8 | 9 | 3 | 3/9 | conv2d=capability, dwconv2d=capability, fc=capability, max_pool2d=reference, concat=reference, resize=reference, softmax=reference, slice=reference, sigmoid=reference |
| k2_conv_micro | fp32 | 2 | 1 | 1/2 | conv2d=capability, relu=reference |
| hello_i8 | int8 | 2 | 1 | 1/2 | fc=capability, relu=reference |
| minimind | fp32 | 6 | 0 | 0/6 | fc=reference(row: fp16/none:na/fp32/none:na/int16/tensor:na/int8/tensor:na, not live for fp32), rope=reference, attention=reference, rms_norm=reference, silu=reference, softmax=reference |
| kvdecode | fp32 | 2 | 0 | 0/2 | attention_cache=reference, rope=reference |
| k2_i8_conv | int8 | 1 | 1 | 1/1 | conv2d=capability |
| detector_tflite | int8 | 11 | 1 | 1/11 | conv2d=capability, concat=reference, activation=reference, mul=reference(row: fp16/none:todo/fp32/none:done/int8/tensor:todo, not live for int8), slice=reference, pad=reference, softmax=reference, add=reference(row: fp16/none:todo/fp32/none:done/int8/tensor:na, not live for int8), max_pool2d=reference, sub=reference(na), resize=reference |
| minimindnano | fp32 | 6 | 0 | 0/6 | fc=reference(row: fp16/none:na/fp32/none:na/int16/tensor:na/int8/tensor:na, not live for fp32), rms_norm=reference, rope=reference, add=reference(row: fp16/none:todo/fp32/none:done/int8/tensor:na, not live for fp32), mul=reference(row: fp16/none:todo/fp32/none:done/int8/tensor:todo, not live for fp32), attention=reference |

## 每一格为什么是它（xnnpack）

| 模型格 | 机制 | 依据 |
|---|---|---|
| conv2d (fp32) | capability `infr_backend_conv2d_f32` | `conv2d.cpp`，守卫 `INFR_WITH_XNNPACK`：live |
| conv2d (int8) | capability `infr_backend_conv2d_i8` | `conv2d.cpp`，守卫 `INFR_WITH_XNNPACK`：live |
| dwconv2d (fp32) | capability `infr_backend_conv2d_f32` | `conv2d.cpp (grouped)`，守卫 `INFR_WITH_XNNPACK`：live |
| dwconv2d (int8) | capability `infr_backend_conv2d_i8` | `conv2d.cpp (grouped, G-390)`，守卫 `INFR_WITH_XNNPACK`：live |
| fc (int8) | capability `infr_backend_fc_i8` | `graph_exec.cpp`，守卫 `INFR_WITH_XNNPACK`：live |
| add | kernel row | 矩阵：fp16/none:todo/fp32/none:done/int8/tensor:na |
| div | kernel row | 矩阵：na |
| leaky_relu | kernel row | 矩阵：na |
| lut | kernel row | 矩阵：na |
| maximum | kernel row | 矩阵：na |
| minimum | kernel row | 矩阵：na |
| mul | kernel row | 矩阵：fp16/none:todo/fp32/none:done/int8/tensor:todo |
| sub | kernel row | 矩阵：na |

`na` 不是缺口：卷积与 `fc` 没有 kernel row 是**结构性**的（签名不带形状，G-387/G-389），
它们的工作在能力接缝上；表里 `capability` 那一行才是它们的答案。
