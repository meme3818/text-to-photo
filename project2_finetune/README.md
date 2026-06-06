# Stable Diffusion 微调与改进

课程实验项目二：在项目一基础上，加载数据集、用 LoRA 微调 SD v1.5，并对比微调前后效果。

## 环境

- Python 3.10，PyTorch 2.x（CUDA）
- GPU 显存建议 ≥ 6GB
- 模型共用项目一：`../project1_reproduce/models/sd-v1-5`

## 安装

```bash
conda activate DL310
cd project2_finetune
pip install -r requirements.txt
python download_model.py --check
```

## 怎么运行

### 正式实验（推荐）

数据来源：

| 数据集 | 用途 | 来源 |
|--------|------|------|
| Text2image-ChinesePainting | 水墨画，2192 张 | Hugging Face |
| Food-101 | 写实摄影，默认 300 张 | Hugging Face |

```bash
# 一键跑完：下载 → 训练 → 对比
python run_real_experiment.py

# 分步执行
python download_real_datasets.py
python train_lora.py
python compare.py --seed 42
```

写实风格微调（实验要求 3）：

```bash
python download_real_datasets.py --dataset realistic
python train_lora.py --dataset realistic --output-dir outputs/checkpoints/realistic_lora --max-steps 1000
```

### 演示流程（验证代码能跑通）

用程序生成的占位图，不依赖外网下载：

```bash
python create_demo_data.py
python train_lora.py --output-dir outputs/checkpoints/ink_wash_lora_demo --max-steps 800
python compare.py --seed 42 --lora outputs/checkpoints/ink_wash_lora_demo/lora_final
```

### 单张生成（PyCharm 直接运行 generate.py）

编辑 `config.yaml`：

```yaml
generation:
  poem: 静夜思
  seed: 42
  lora_path: outputs/checkpoints/ink_wash_lora_real/lora_final
```

保存后运行 `generate.py`。

### 命令行

```bash
# 指定诗名 + LoRA
python generate.py --poem 江雪 --seed 42 --lora outputs/checkpoints/ink_wash_lora_real/lora_final

# Text Encoder 一并微调（显存更高）
python train_lora.py --train-text-encoder

# 参数扫描
python param_sweep.py

# 只重新生成分析报告
python compare.py --analyze-only outputs/comparison/20260605_215450
```

### PyCharm 入口

- `run_real_experiment.py` — 正式实验全流程
- `run_train.py` — 仅训练
- `run_compare.py` — 仅对比

## 输出说明

- `outputs/checkpoints/ink_wash_lora_real/lora_final/` — 水墨画 LoRA 最终权重
- `outputs/comparison/{时间戳}/` — baseline 与 finetuned 对比图
- `outputs/comparison/{时间戳}/ANALYSIS.md` — 自动生成的对比分析
- `outputs/sweeps/` — 参数扫描结果（运行 param_sweep.py 后生成）

## 项目文件

| 文件 | 说明 |
|------|------|
| `config.yaml` | 训练与推理配置 |
| `download_model.py` | 检查模型（复用项目一） |
| `download_real_datasets.py` | 下载真实训练数据 |
| `create_demo_data.py` | 生成演示用占位图 |
| `prepare_dataset.py` | 整理本地 JPG 为 metadata |
| `train_lora.py` | LoRA 训练 |
| `generate.py` | 推理（支持 LoRA） |
| `compare.py` | 微调前后批量对比 |
| `param_sweep.py` | steps / guidance 扫描 |
| `run_real_experiment.py` | 正式实验一键入口 |
| `src/dataset.py` | 数据加载 |
| `src/lora_utils.py` | LoRA 工具 |
| `src/analysis_utils.py` | 对比指标 |
| `prompts/poetry_prompts.csv` | 10 首古诗及英文 prompt |
| `EXPERIMENT_REPORT.md` | 实验报告参考 |

## 数据集格式

CSV 或 Parquet，至少两列：

| 列 | 说明 |
|----|------|
| `image_path` | 相对 `images/` 的文件名 |
| `caption` | 英文描述 |

自有数据整理：

```bash
python prepare_dataset.py --images ./my_ink --output data/ink_wash --format csv
```

## 常见问题

**Q: generate.py 提示 LoRA 路径不存在？**  
先运行 `train_lora.py`，确认 `outputs/checkpoints/ink_wash_lora_real/lora_final/unet/` 存在。

**Q: 加载 LoRA 后报 `_hf_hook` 错误？**  
LoRA 和 cpu_offload 不兼容，有 LoRA 时会自动关掉 offload。

**Q: ANALYSIS.md 显示 Δ=0？**  
自动指标只看灰度和留白，看不出笔意变化，需要直接对比 PNG 截图写报告。

**Q: 下载数据集超时？**  
脚本会先试直连、再试 hf-mirror，多跑几次或挂代理。

**Q: 中间 checkpoint 能删吗？**  
`lora_step_*` 是训练中途备份，保留 `lora_final` 即可。

## 实验报告

见 [EXPERIMENT_REPORT.md](./EXPERIMENT_REPORT.md)。对比数据可引用 `outputs/comparison/.../ANALYSIS.md`。
