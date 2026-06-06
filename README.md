# 古诗转水墨画 — Stable Diffusion 文生图与 LoRA 微调

> 课程实验：基于 PyTorch 与 Stable Diffusion v1.5，实现「以诗绘景、以景传情」的古诗水墨意境可视化。

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Stable Diffusion v1.5](https://img.shields.io/badge/Model-SD%20v1.5-green.svg)](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)

---

## 实验简介

古诗以凝练语言构建虚实相生的意境，水墨画以晕染技法勾勒形神兼备的画面。本仓库将二者结合，利用 **文本驱动的图像生成** 技术，探索古诗意境的自动可视化。

实验分为两个独立子项目：

| 子项目 | 目录 | 目标 |
|--------|------|------|
| **项目一：复现** | [`project1_reproduce/`](./project1_reproduce/) | 部署 SD v1.5，跑通文生图流程，理解 Latent Diffusion 原理 |
| **项目二：微调与改进** | [`project2_finetune/`](./project2_finetune/) | 自研数据加载与 LoRA 训练代码，对比微调前后效果，探索参数优化 |

```
古诗文本 ──→ CLIP 文本编码 ──→ 条件向量
                                    ↓
随机噪声 ──→ UNet 逐步去噪（+ LoRA 微调）──→ VAE 解码 ──→ 水墨画图像
```

---

## 实验要求对照

| 要求 | 对应实现 | 入口 |
|------|----------|------|
| (1) 部署 SD v1.5，实现文生图，说明原理与流程 | 项目一 | [`generate.py`](./project1_reproduce/generate.py)、[`demo_diffusion_steps.py`](./project1_reproduce/demo_diffusion_steps.py) |
| (2) 参考开源项目自写代码，加载数据集并微调 | 项目二 | [`src/dataset.py`](./project2_finetune/src/dataset.py)、[`train_lora.py`](./project2_finetune/train_lora.py) |
| (3) 使用其他数据集微调（如实写风格） | 项目二 | [`download_real_datasets.py`](./project2_finetune/download_real_datasets.py) `--dataset realistic` |
| (4) 分析效果，提出改进方向 | 两项目 | [`compare.py`](./project2_finetune/compare.py) 生成 `ANALYSIS.md` |
| (5) 调整参数或换模型尝试更好效果 | 项目二 | [`param_sweep.py`](./project2_finetune/param_sweep.py)、`config.yaml` |
| (6) LoRA / Text Encoder 微调，展示前后差异 | 项目二 | [`train_lora.py`](./project2_finetune/train_lora.py) `--train-text-encoder`、[`compare.py`](./project2_finetune/compare.py) |

详细原理说明与报告撰写参考见各子目录下的 [`EXPERIMENT_REPORT.md`](./project1_reproduce/EXPERIMENT_REPORT.md)。

---

## 环境要求

| 项目 | 推荐配置 |
|------|----------|
| 操作系统 | Windows 10/11 或 Linux |
| Python | 3.10 |
| 深度学习框架 | PyTorch 2.x（CUDA） |
| GPU | 单块 NVIDIA GPU，显存 ≥ 6GB（推荐 RTX 3090 / 3060 及以上） |
| 基础模型 | [Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) |

建议使用 Conda 创建独立环境：

```bash
conda create -n sd-poetry python=3.10 -y
conda activate sd-poetry
```

---

## 快速开始

### 第一步：项目一 — 部署模型并文生图

```bash
cd project1_reproduce
pip install -r requirements.txt
python download_model.py          # 下载 SD v1.5 权重到 ./models/sd-v1-5
python download_model.py --check  # 校验模型完整性

# 单张生成（默认《静夜思》）
python generate.py --poem 静夜思 --seed 42 --low-vram

# 批量生成 10 首古诗
python run_batch.py
```

生成结果保存在 `project1_reproduce/outputs/`。

### 第二步：项目二 — LoRA 微调与效果对比

项目二共用项目一下载的模型权重（`../project1_reproduce/models/sd-v1-5`）。

```bash
cd ../project2_finetune
pip install -r requirements.txt
python download_model.py --check

# 一键正式实验：下载数据集 → 训练 LoRA → 微调前后对比
python run_real_experiment.py

# 或分步执行
python download_real_datasets.py
python train_lora.py
python compare.py --seed 42
```

微调后的 LoRA 权重：`project2_finetune/outputs/checkpoints/ink_wash_lora_real/lora_final/`  
对比结果与自动分析报告：`project2_finetune/outputs/comparison/{时间戳}/`

---

## 仓库结构

```
baseline/
├── README.md                          # 本文件（总览）
├── project1_reproduce/                # 项目一：SD v1.5 文生图复现
│   ├── config.yaml                    # 推理配置
│   ├── download_model.py              # 模型下载
│   ├── generate.py                    # 单张/批量文生图
│   ├── run_batch.py                   # 10 首古诗批量入口
│   ├── demo_diffusion_steps.py        # 扩散过程分步演示
│   ├── prompts/poetry_prompts.csv     # 古诗与英文 prompt
│   ├── EXPERIMENT_REPORT.md           # 实验报告参考
│   └── README.md                      # 项目一详细说明
│
└── project2_finetune/                 # 项目二：数据集加载 + LoRA 微调
    ├── config.yaml                    # 训练与推理配置
    ├── src/
    │   ├── dataset.py                 # CSV / Parquet 数据加载
    │   ├── lora_utils.py              # LoRA 注入与加载
    │   ├── pipeline_utils.py          # 推理 Pipeline 封装
    │   └── analysis_utils.py          # 对比指标与分析报告
    ├── train_lora.py                  # LoRA 训练主程序
    ├── generate.py                    # 支持 LoRA 的推理
    ├── compare.py                     # 微调前后批量对比
    ├── param_sweep.py                 # 推理参数扫描
    ├── run_real_experiment.py         # 正式实验一键入口
    ├── download_real_datasets.py      # 下载真实训练数据
    ├── prepare_dataset.py             # 整理本地 JPG 为 metadata
    ├── create_demo_data.py            # 离线演示用占位数据
    ├── data/                          # 训练数据集（需下载或自行准备）
    ├── EXPERIMENT_REPORT.md           # 实验报告参考
    └── README.md                      # 项目二详细说明
```

> **注意**：模型权重（`models/sd-v1-5/`，约 4GB）与训练输出（`outputs/`）已通过 `.gitignore` 排除，克隆仓库后需自行下载模型并运行训练脚本。

---

## 数据集

### 古诗 Prompt（推理用）

两项目均内置 10 首经典古诗及对应英文 prompt，见 [`project1_reproduce/prompts/poetry_prompts.csv`](./project1_reproduce/prompts/poetry_prompts.csv)：

静夜思、山居秋暝、使至塞上、绝句、江雪、望庐山瀑布、枫桥夜泊、饮湖上初晴后雨、登鹳雀楼、早发白帝城

### 微调训练集（项目二）

| 数据集 | 风格 | 格式 | 来源 |
|--------|------|------|------|
| Text2image-ChinesePainting | 中国水墨画（2192 张） | CSV + JPG | [Hugging Face](https://huggingface.co/datasets) |
| Food-101 | 写实摄影（默认 300 张） | Parquet + JPG | [Hugging Face](https://huggingface.co/datasets) |

CSV / Parquet 至少包含两列：

| 列名 | 说明 |
|------|------|
| `image_path` | 相对 `images/` 目录的文件名 |
| `caption` | 英文图像描述 |

自有数据整理示例：

```bash
python prepare_dataset.py --images ./my_ink --output data/ink_wash --format csv
```

---

## 核心命令速查

### 项目一

```bash
python generate.py --poem 江雪 --seed 42 --low-vram     # 指定诗名
python generate.py --random --low-vram                    # 随机 seed
python demo_diffusion_steps.py                            # 分步演示扩散过程
```

### 项目二

```bash
python run_real_experiment.py                             # 正式实验全流程
python train_lora.py --train-text-encoder                 # 同时微调 Text Encoder
python generate.py --poem 静夜思 --lora outputs/checkpoints/ink_wash_lora_real/lora_final
python param_sweep.py                                     # steps × guidance 扫描
python compare.py --analyze-only outputs/comparison/xxx   # 仅重新生成分析报告
```

更多参数与 PyCharm 运行方式，见各子项目 README。

---

## 效果展示

运行 `compare.py` 后，可在 `outputs/comparison/{时间戳}/` 查看：

- `baseline/` — 微调前（原始 SD v1.5）生成图
- `finetuned/` — 微调后（加载水墨 LoRA）生成图
- `ANALYSIS.md` — 自动对比分析与改进建议
- `analysis_stats.json` — 量化指标（灰度、留白等）

> 自动指标主要反映色调与构图差异，水墨笔意等主观质量仍需人工目视对比写入实验报告。

---

## 技术栈

- **深度学习**：PyTorch、diffusers、transformers、accelerate、peft
- **数据处理**：NumPy、Pandas、PyArrow、datasets
- **图像**：Pillow
- **配置**：YAML

---

## 常见问题

**Q: 克隆后无法直接生成图片？**  
需先在 `project1_reproduce` 下运行 `python download_model.py` 下载模型权重。

**Q: 显存不足（OOM）？**  
保持 `config.yaml` 中 `low_vram: true`，或命令行加 `--low-vram`；训练时使用 LoRA + gradient checkpointing + fp16。

**Q: 项目二找不到模型？**  
确认项目一模型已下载，路径为 `project1_reproduce/models/sd-v1-5/`。

**Q: 下载 Hugging Face 数据集超时？**  
脚本会自动尝试镜像源；也可多次重试或配置代理。

**Q: LoRA 加载报 `_hf_hook` 错误？**  
LoRA 与 CPU offload 不兼容，加载 LoRA 时会自动关闭 offload。

---

## 参考资料

- [Python 教程](https://www.runoob.com/python3/python3-tutorial.html)
- [NumPy 文档](https://www.numpy.org)
- [scikit-learn 文档](https://scikit-learn.org)
- [PyTorch 文档](https://pytorch.org/)
- [Stable Diffusion v1.5 模型权重](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
- 论文：*High-Resolution Image Synthesis with Latent Diffusion Models* (Rombach et al., 2022)

---

## 提交说明

本仓库为课程设计配套代码，提交内容包含：

1. **完整源代码**（项目一 + 项目二）
2. **课程设计报告**（参考各子目录 `EXPERIMENT_REPORT.md` 撰写，建议 ≤ 30 页）

### 学术诚信

- 严禁抄袭；代码与报告将进行查重与人工复查
- 严格遵守模型与数据集版权，不得用于商业用途
- SD v1.5 权重遵循 [CreativeML Open RAIL-M 许可证](https://huggingface.co/spaces/CompVis/stable-diffusion-license)

---

## License

本项目代码仅供课程学习使用。Stable Diffusion v1.5 模型权重及下游生成内容须遵守其原始许可证条款。
