---
slug: real-time-audio
projects: [infinfer]
title: "20 ms 里的关键词识别：实测 1.29 倍预算，如实写"
outcome: "真实导出的 int8 关键词模型在 QEMU Cortex-M4 上通过，但记录到 1,652,346 条指令，超过 20 ms、64 MHz、IPC=1 的 1,280,000 条预算。"
summary: "同一套组合层可以在 20 ms 窗口上跑关键词模型，但这一页的重点是清楚报出超预算，而不是把它藏起来。"
audience: [音频算法, MCU 部署, 选型评估]
tags: [语音, 关键词识别, 指令预算]
cover: assets/cases/real-time-audio.png
coverAlt: "30 ms 分析窗与 20 ms 步进的重叠时间线"
figureCaption: "30 ms 窗与 20 ms 步进的特征时间线；不显示麦克风采样或识别准确率。"
source:
  label: "Always-on keyword spotting: a 20 ms budget the M4 misses"
  url: "docs/infinfer/showcase/real-time-audio.html"
featured: false
order: 3
reviewed_at: "2026-12-15"
visible: true
---

## 场景

常开关键词识别要在每个 20 ms 窗口里给出分类，功耗和内存都很紧。

## 问题

“能跑”与“能在周期内跑完”是两件事；如果把超预算的读数藏进平均值，展示就失去了意义。

## 方案

- 输入是 49×40×1 的 int8 特征图，模型输出四个 int8 logits，期望值为 -128, 81, 99, 110。
- 同一组合层在 host 与 QEMU m4-an386 上运行 k8 目标链；指令预算按 64 MHz、20 ms、IPC=1 折算为 1,280,000 条。
- 时间线图明确 30 ms 分析窗与 20 ms 步进；前端（麦克风/ADC/特征提取）不计入本图。

## 结果

目标链在 host 和 QEMU m4-an386 上通过；记录指令数为 1,652,346，对 1,280,000 条预算的比值是 1.29x。

## 边界

不是唤醒词产品，不含麦克风/ADC 前端；不是语音准确率评测；不是芯片实测时间；不承诺每个窗口都能装下，当前读数就是超预算。
