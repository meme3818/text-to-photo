# 实验报告参考 — 项目二：Stable Diffusion 微调与改进

> 安装与运行见 [README.md](./README.md)。本文件供撰写课程设计报告时参考。

---

## 1. 实验背景与目标

项目一完成了 SD v1.5 部署与 10 首古诗的文生图。项目二在此基础上：

1. 加载 CSV / Parquet 数据集，用 LoRA 微调 UNet
2. 准备第二套数据集（写实摄影）做风格对比
3. 对比微调前后生成效果
4. 扫描推理参数（steps、guidance_scale）
5. 验证 LoRA 低显存微调方案

---

## 2. 实验环境

| 项目 | 配置 |
|------|------|
| 系统 | Windows 10/11 |
| Python | 3.10（Conda 环境 DL310） |
| 框架 | PyTorch 2.x + diffusers + peft |
| GPU | NVIDIA GeForce RTX 5060 Laptop 8GB |
| 基础模型 | SD v1.5（共用项目一 `../project1_reproduce/models/sd-v1-5`） |

---

## 3. 算法原理

### 3.1 LoRA 微调

全量微调 UNet 约 860M 参数，显存不够。LoRA 只在注意力层加低秩矩阵：

```
W' = W + B × A    （rank=16 时约 3.2M 可训练参数）
```

### 3.2 训练流程

```
图像 → VAE 编码 → 潜变量
caption → CLIP → 条件向量
随机加噪 → UNet 预测噪声 → MSE 损失 → 只更新 LoRA 层
```

VAE 冻结；Text Encoder 默认也冻结，需要时加 `--train-text-encoder`。

### 3.3 数据集格式

`data/ink_wash/metadata.csv`（水墨，CSV）或 `data/realistic/metadata.parquet`（写实，Parquet）：

```csv
image_path,caption
painting_0000.jpg,"Chinese ink wash painting, misty mountains..."
```

---

## 4. 代码说明

| 文件 | 作用 |
|------|------|
| `src/dataset.py` | 读 CSV/Parquet，加载图片，做 512 预处理 |
| `src/lora_utils.py` | LoRA 注入、保存、推理加载 |
| `src/analysis_utils.py` | 对比图算指标、写 ANALYSIS.md |
| `train_lora.py` | 训练主程序 |
| `generate.py` | 推理，支持加载 LoRA |
| `compare.py` | 固定 seed 批量出图 + 写分析报告 |
| `param_sweep.py` | 扫描 steps × guidance |
| `download_real_datasets.py` | 从 HF 下载真实训练数据 |

### train_lora.py 主要步骤

1. 加载 VAE / UNet / Text Encoder
2. 给 UNet 注入 LoRA
3. 读数据集，fp16 混合精度训练
4. 每 300 步保存中间 checkpoint 和验证图
5. 结束保存 `lora_final/`

---

## 5. 实验步骤

### 5.1 演示阶段（验证代码）

```bash
python create_demo_data.py
python train_lora.py --output-dir outputs/checkpoints/ink_wash_lora_demo --max-steps 800
python compare.py --seed 42 --lora outputs/checkpoints/ink_wash_lora_demo/lora_final
```

**预期：** 流程能跑通，但微调效果有限（占位图不是真水墨画）。

### 5.2 正式实验（真实数据）

| 数据集 | 规模 | 来源 |
|--------|------|------|
| 水墨画 | 2192 张 + 英文描述 | [zqman/Text2image-ChinesePainting](https://huggingface.co/datasets/zqman/Text2image-ChinesePainting) |
| 写实摄影 | 300 张 | [ethz/food101](https://huggingface.co/datasets/ethz/food101) |

```bash
python download_real_datasets.py
python train_lora.py
python compare.py --seed 42
python train_lora.py --dataset realistic --output-dir outputs/checkpoints/realistic_lora
python param_sweep.py
```

**预期：** `outputs/comparison/{时间戳}/` 下有 baseline 和 finetuned 各 10 张对比图。

---

## 6. 效果分析

### 6.1 自动指标说明

| 指标 | 含义 |
|------|------|
| ink_score | 0~100，综合灰度、留白、低饱和 |
| style_grade | ink_score 换算成 1~5 分 |
| Δink | 微调后 − 微调前 |

> 这些指标只能粗略反映画面特征，报告里必须附 PNG 截图做人工判断。

### 6.2 演示阶段结果（占位图训练）

数据来源：`create_demo_data.py` 生成的 20 张假图，LoRA rank=8，800 step。

- 10 首诗平均 ink_score：65.6 → 65.6（Δ0.0）
- 微调前后像素级一致，符合预期（训练数据和古诗 prompt 无关）

### 6.3 正式实验结果（真实水墨画训练）

数据来源：2192 张中国山水画，LoRA rank=16，1500 step。  
对比目录：`outputs/comparison/20260605_215450/`

| 诗名 | 微调前 | 微调后 | ink前 | ink后 | Δink |
|------|--------|--------|-------|-------|------|
| 使至塞上 | 2.1 | 2.1 | 41.8 | 41.8 | 0.0 |
| 江雪 | 2.7 | 2.7 | 54.6 | 54.6 | 0.0 |
| 登鹳雀楼 | 1.8 | 1.8 | 35.8 | 35.8 | 0.0 |
| 其余 7 首 | 1.8~2.7 | 同左 | 36~53 | 同左 | 0.0 |

汇总：平均 ink_score 44.6 → 44.6（Δ0.0），自动指标未检出变化。

### 6.4 分析与改进方向

| 现象 | 可能原因 | 改进 |
|------|---------|------|
| 自动指标 Δ=0 | 指标只看灰度/留白，对笔意、构图不敏感 | 报告以截图对比为主 |
| 正式实验分数低于演示 | 真实训练后 base 出图风格有变化，指标未跟上 | 人工标注几组主观评分 |
| 留白普遍偏低（<3%） | SD 1.5 偏写实构图 | prompt 加 white space、minimalist |
| 训练 caption 是风景描述 | 和古诗意境 prompt 不完全匹配 | 按诗意重写部分 caption |
| loss 已收敛 | 1500 step 可能仍不够 | 试 2000 step 或 rank=32 |

---

## 7. 调试过程

### 7.1 验证阶段 dtype 报错

训练到 validation 步骤时，scheduler 输出 float32 但 VAE 要 float16，解码报错。

**处理：** validation 里把 latents 转 float16 再送 VAE。

### 7.2 LoRA + cpu_offload 冲突

加载 LoRA 后推理报 `_hf_hook` 相关错误。

**处理：** `generate.py` 检测到有 LoRA 时关掉 cpu_offload，改 GPU 直载。

### 7.3 6GB 显存训练

RTX 3060/5060 笔记本显存紧张。

**处理：** batch=1、gradient_accumulation=4、fp16、gradient_checkpointing。

### 7.4 数据集下载

国内直连 Hugging Face 有时超时；Food-101 全量下载很慢。

**处理：** 水墨画用 parquet 一次拉取；Food-101 用 streaming 只取 300 张；失败时自动换 hf-mirror。

---

## 8. LoRA 与显存（要求 6）

| 方式 | 可训练参数 | 本机显存 | 说明 |
|------|-----------|---------|------|
| Base 推理 | 0 | ~4GB | 项目一 |
| UNet LoRA (rank=16) | ~3.2M | ~6-8GB 训练 | 本项目默认 |
| + Text Encoder LoRA | 更多 | 更高 | 可选 |

LoRA 只训约 0.4% 参数，笔记本显卡可以跑；全量 UNet 微调需要 24GB 级显卡。

---

## 9. 与项目一的关系

| | 项目一 | 项目二 |
|--|--------|--------|
| 任务 | 部署 + 推理 | 微调 + 对比 |
| 输出 | `outputs/batch/` | `outputs/comparison/` + ANALYSIS.md |
| 模型 | SD v1.5 原版 | SD v1.5 + LoRA |

报告建议并列展示项目一 batch 图与项目二 comparison 目录下的 baseline/finetuned 截图。

---

## 10. 报告结构建议

1. 摘要  
2. 背景与目的  
3. 实验环境  
4. 算法原理（第 3 节）  
5. 代码设计与实现（第 4 节）  
6. 实验过程（第 5 节 + 截图）  
7. 效果分析（第 6 节，附对比截图）  
8. 调试过程（第 7 节）  
9. 总结  
10. 参考文献  

---

## 11. 参考文献

1. Rombach R. et al. High-Resolution Image Synthesis with Latent Diffusion Models. CVPR, 2022.  
2. Hu E. J. et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR, 2022.  
3. Ruiz N. et al. DreamBooth: Fine Tuning Text-to-Image Diffusion Models. CVPR, 2023.  
4. Hugging Face Diffusers: https://huggingface.co/docs/diffusers  
5. Hugging Face PEFT: https://huggingface.co/docs/peft  
