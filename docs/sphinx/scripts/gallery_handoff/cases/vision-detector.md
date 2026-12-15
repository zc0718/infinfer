---
slug: vision-detector
projects: [infinfer]
title: "进阶视觉：检测框与 NMS 的 MCU 指令账单"
outcome: "固定夹具的检测器与 NMS 在 host 和 QEMU Cortex-M4 上通过；检测器单帧 28,266,261 条指令，远高于 30 fps 对应的 2,133,333 条预算。"
summary: "非最大值抑制（NMS）保留最高分框并删掉重叠框；这一页展示图执行与成本边界，不冒充训练好的检测器或 mAP 评测。"
audience: [视觉算法, MCU 部署, 审计]
tags: [视觉, 检测器, NMS, 指令预算]
cover: assets/cases/vision-detector.png
coverAlt: "固定检测器夹具经 NMS 后选出的检测框"
figureCaption: "固定种子夹具经 NMS 选出的框；不是 mAP，也不是训练好的检测器。"
source:
  label: "Detector + NMS on Cortex-M4: why 30 fps is out of reach"
  url: "docs/infinfer/showcase/vision-detector.html"
featured: false
order: 5
reviewed_at: "2026-12-15"
visible: true
---

## 场景

视觉检测流水线给出大量重叠候选框，需要后处理选出最终结果；同时要在小核上知道成本是否落在帧预算内。

## 问题

检测器和 NMS 常被混成一句“能跑视觉”，既没有区分算术与选择步骤，也没有把 M4 上超出 30 fps 预算的事实说出来。

## 方案

- 检测器为 54 节点 / 70 槽的 YOLO 式图，int8 权重 blob 为 11,488 B（fp32 为 27,192 B），arena 60 KiB。
- NMS 返回选中下标，按整数相等校验；检测器与 NMS 分别有目标 KAT 链。
- 预算按 64 MHz、IPC=1、30 fps 折算为 2,133,333 条指令/帧，记录真实指令数与预算的比值。

## 结果

host 与 QEMU m4-an386 均通过；检测器目标记录 28,266,261 条指令，Renode STM32F407 记录 48,646,710 条，NMS 为 147,093 条；检测器明显超出 30 fps 预算。

## 边界

不是训练好的检测器，权重为固定种子夹具；不是 mAP 评测；不是 30 fps 承诺；指令数不是芯片周期或墙上时钟时间；物理板卡内存预算尚未记录。
