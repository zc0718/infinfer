---
slug: mcu-decoder
projects: [infinfer]
title: "让语言模型在 MCU 上吐字：真实 token 流与最后一格内存预算"
outcome: "宿主解码器参考按行对称 int8 存储权重后逐 token 输出；同一套算子词汇把 13,468 B 的单层解码器 blob 跑在模拟 MCU 上，真实芯片内存预算仍未完成。"
summary: "GIF 中的每个 token 都来自真实模型与真实概率；页面同时说清宿主参考和 13,468 B 单层 MCU 夹具不是同一个模型。"
audience: [嵌入式部署, 选型评估]
tags: [LLM, int8, MCU, token]
cover: assets/cases/mcu-decoder.gif
coverAlt: "宿主解码器逐 token 生成与 top-5 概率动画"
figureCaption: "宿主解码器 int8 权重的贪心 token 流；不显示 13,468 B MCU 夹具或真实芯片。"
source:
  label: "LLM on MCU: a 13 KB decoder graph"
  url: "docs/infinfer/showcase/mcu-decoder.html"
featured: true
order: 4
reviewed_at: "2026-12-15"
visible: true
---

## 场景

在几 MB 内存的 MCU 上谈“大模型”往往只剩口号；需要让读者看到真实的吐字过程，同时
不把它说成已经装进了芯片。

## 问题

把宿主模型动画说成 MCU 现场结果，或者把手写文本当作模型输出，都会让展示失去可信度。
必须把宿主参考、图谱证明和芯片内存预算分开。

## 方案

- 宿主解码器参考：按行对称 int8 权重存储后贪心解码，记录 61 个 token 与每步 top-5
  概率。
- 同一套算子词汇用 13,468 B 的单层 int8 静态镜像（对比 fp32 的 18,860 B，arena
  2,448 个 float）在 QEMU Cortex-M4 与 Renode STM32F407/STM32F767 上跑通。
- 页面把四级梯子与三个数字放到 Proof，GIF 和浓缩代码块留在第一屏；所有动画文本来自
  真实 token 记录。

## 结果

宿主上小图的 logits 与独立参考差 6e-8；int8 静态镜像 13,468 B；在 QEMU Cortex-M4
与 Renode 模型上通过 prompt 与三步解码缓存对拍；真实芯片的整模型内存预算尚未给出。

## 边界

不是 int8 算术（int8 只是权重存储，点积在 fp32 做）；不是速度承诺；13,468 B 单层夹
具不是可部署尺寸的完整模型；不是任务准确率评测；真实芯片的 flash/RAM/arena 预算仍
为 not yet。
