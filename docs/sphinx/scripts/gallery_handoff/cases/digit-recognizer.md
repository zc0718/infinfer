---
slug: digit-recognizer
projects: [infinfer]
title: "手写数字：一份 37,160 B blob，跨 MCU 与 SoC"
outcome: "一个 9,098 参数的小 CNN 从同一份 37,160 B blob 在 Cortex-M4 模型与 AArch64 Linux 上读出 MNIST 手写数字，留出集准确率 98.21%。"
summary: "同一个模型文件先在 QEMU Cortex-M4 上跑，再在 AArch64 Linux 用户态跑；十张测试样例全部正确，100 个 logits 与 ONNX Runtime 最大差 5.722e-06。"
audience: [嵌入式工程师, 视觉入门, 选型评估]
tags: [视觉, MNIST, 跨平台]
cover: assets/cases/digit-recognizer.gif
coverAlt: "十张 MNIST 手写数字测试样例与真实概率输出"
figureCaption: "十张测试样例的预测过程；98.21% 来自完整 10,000 张测试集，不是这十张图。"
source:
  label: "A 37 KB .infr reads handwritten digits on MCU and SoC"
  url: "docs/infinfer/showcase/digit-recognizer.html"
featured: true
order: 1
reviewed_at: "2026-12-15"
visible: true
---

## 场景

小设备要认出手写数字，不想为 MCU 和主控各维护一套模型文件。

## 问题

同一个模型既要让没有操作系统的小核运行，也要让 Linux 侧复用；同时必须能说清它到底在什么数据上测过、准确率是多少。

## 方案

- 用 60,000 张 MNIST 训练图像训练一个 9,098 参数的小 CNN，输入为 28×28 归一化灰度图。
- 导出为一份 37,160 B 的 int8-free 图 blob（6 个 blob 节点 / 12 个槽），宿主、Cortex-M4 与 AArch64 Linux 读同一份字节。
- 十张跨目标样例包含每个数字一张正确分类的测试图，所有 100 个 logits 对齐 ONNX Runtime。

## 结果

留出集 10,000 张测试图上准确率 98.21%；十张插图 10/10 正确；同一 blob 在 host、QEMU m4-an386、aarch64-linux 上全部通过。

## 边界

不是生产 OCR，不含相机/预处理；98.21% 是干净 MNIST 测试集结果，不是任意手写；尚未记录物理板卡的延迟与 flash/RAM 预算；当前 blob 权重为 fp32，不代表 int8 模型。
