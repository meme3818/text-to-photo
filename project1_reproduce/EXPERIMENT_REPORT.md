# 实验报告参考 — 项目一：Stable Diffusion v1.5 文生图复现

> 安装与运行见 [README.md](./README.md)。本文件供撰写课程设计报告时参考。

---

## 1. 实验背景与目标

古诗与水墨画在意境表达上高度契合。本实验使用 Stable Diffusion v1.5，将文本描述转换为图像，初步探索「古诗 → 水墨画」的自动生成。

**目标：**

1. 部署 SD v1.5，完成文生图推理
2. 理解 Latent Diffusion 的基本流程
3. 编写 10 组古诗 prompt 并批量测试
4. 记录调试过程，分析效果与改进方向

---

## 2. 实验环境

| 项目 | 配置 |
|------|------|
| 系统 | Windows 10/11 |
| Python | 3.10 |
| 框架 | PyTorch 2.x + diffusers |
| GPU | RTX 3060 Laptop 6GB |
| 模型 | stable-diffusion-v1-5（本地 `./models/sd-v1-5`） |

---

## 3. 算法原理

### 3.1 Latent Diffusion 总体流程

SD 在潜空间（64×64×4）做扩散去噪，再用 VAE 解码为 512×512 图像，比直接在像素空间扩散省算力。

```
Prompt → CLIP Text Encoder → 条件向量
                                  ↓
随机噪声 → UNet 逐步去噪（Cross-Attention 融合文本）→ VAE 解码 → 图像
```

### 3.2 主要模块

| 模块 | 功能 |
|------|------|
| CLIP Tokenizer + Text Encoder | 文本转 77×768 向量 |
| UNet | 预测噪声、融合文本条件 |
| VAE | 潜变量与图像互转 |
| Scheduler | 控制去噪步长 |

### 3.3 Classifier-Free Guidance

推理时同时计算「有条件」和「无条件」噪声预测，按 guidance_scale 加权，使结果更贴近 prompt。本实验默认 7.5。

### 3.4 随机种子

相同 prompt + 相同 seed → 相同图像（可复现）；seed = -1 时不固定 generator，每次不同。

---

## 4. 代码说明

### 4.1 文件分工

| 文件 | 作用 |
|------|------|
| `generate.py` | 加载 Pipeline，完成单张/批量生成 |
| `download_model.py` | 从 ModelScope 下载权重 |
| `demo_diffusion_steps.py` | 分步调用 CLIP/UNet/VAE，便于理解流程 |
| `config.yaml` | 默认诗名、seed、步数等 |
| `poetry_prompts.csv` | 10 首古诗及英文 prompt |

### 4.2 generate.py 核心逻辑

1. 从 `config.yaml` 或命令行读取诗名 / prompt
2. `StableDiffusionPipeline.from_pretrained()` 加载模型
3. 低显存模式下开启 `attention_slicing` 和 `cpu_offload`
4. 调用 `pipe(...)` 生成图像，保存 png 与 json 元数据

### 4.3 参数来源优先级

```
命令行 --poem / --index  >  config.yaml 的 poem  >  命令行 --prompt  >  config.yaml 的 prompt
命令行 --seed / --random  >  config.yaml 的 seed
```

---

## 5. 实验步骤与预期结果

### 步骤 1：安装依赖

```bash
pip install -r requirements.txt
python download_model.py --check
```

### 步骤 2：单张测试

修改 `config.yaml` 中 `poem: 静夜思`，`seed: 42`，运行 `generate.py`。

**预期：** 输出 `outputs/静夜思_*.png`，控制台显示诗名与原诗。

### 步骤 3：切换诗名

将 `poem` 改为 `江雪`，保持 `seed: 42`，再次运行。

**预期：** 生成不同内容的图像，文件名前缀为 `江雪_`。

### 步骤 4：随机 seed 对比

同一诗名，分别设 `seed: 42` 和 `seed: -1` 各运行一次。

**预期：** seed=42 两次结果相同；seed=-1 两次结果不同。

### 步骤 5：批量生成

运行 `run_batch.py`。

**预期：** `outputs/batch/` 下 10 张图及 manifest 清单。

### 步骤 6：分步演示

```bash
python demo_diffusion_steps.py --prompt "Chinese ink wash painting, misty mountains"
```

**预期：** 控制台打印各模块加载与去噪进度，输出 `outputs/demo_stepwise.png`。

---

## 6. 古诗 Prompt 设计

SD 1.5 的 CLIP 以英文为主，因此将古诗意境译为英文描述，并加入 `ink wash`、`shuimo` 等风格词。

| 诗名 | 意境关键词 |
|------|-----------|
| 静夜思 | moonlight, quiet courtyard, frost-like light |
| 江雪 | snow river, lone fisherman, white space |
| 使至塞上 | desert, straight smoke, setting sun |
| 望庐山瀑布 | waterfall, mist, vertical composition |

完整内容见 `prompts/poetry_prompts.csv`（共 10 首）。

---

## 7. 调试过程与优化方向

本节记录实验过程中遇到的实际问题及处理方式，可直接写入报告。

### 7.1 模型下载失败

**现象：** 直接运行 `generate.py` 从 Hugging Face 拉取权重，进度卡在 0%。

**原因：** 国内访问 huggingface.co 不稳定；旧版 `huggingface-cli` 已弃用。

**处理：**

- 编写 `download_model.py`，改用 ModelScope 镜像下载
- 跳过 `.bin` 和 `safety_checker`，减少约 5GB 流量
- 下载完成后写入 `config.yaml` 的 `local_path`

### 7.2 PyCharm 运行参数未生效

**现象：** 点击运行后提示未指定 prompt，或输出与预期不符。

**原因：** PyCharm 默认不带命令行参数，脚本读不到 `--poem` / `--prompt`。

**处理：**

- 在 `config.yaml` 增加 `poem` 字段，PyCharm 直接运行也能指定诗名
- 文档中说明可通过 Run → Edit Configurations 填写 Parameters

### 7.3 输出始终为《示例》且无法区分诗名

**现象：** 文件名和日志都显示「示例」，与古诗实验无关。

**原因：** 早期 config 中设置了 `title: 示例` 作为占位符，每次运行都被读取。

**处理：**

- 删除 `title: 示例`，改为 `poem: 静夜思` 从 CSV 读取
- 输出文件名改为 `{诗名}_{时间戳}.png`，并写 json 元数据

### 7.4 seed 设置无效（低显存模式）

**现象：** 即使设 seed=42，结果仍 seemingly 随机；或复现不稳定。

**原因：** 开启 `enable_model_cpu_offload()` 后，`torch.Generator(device="cuda")` 与 Pipeline 内部设备调度不一致。

**处理：**

- 低显存模式下改用 `torch.Generator(device="cpu")`
- 明确约定：seed ≥ 0 固定，seed = -1 或 `--random` 为随机

### 7.5 生成风格不够「水墨」

**现象：** 输出偏写实或西式插画，留白、笔意不足。

**原因：** SD v1.5 是通用模型，未针对国画训练。

**后续（已在项目二完成）：**

- 用水墨画数据集做 LoRA 微调（见 `project2_finetune`）
- 对比微调前后效果，扫描 steps / guidance 参数

### 7.6 显存不足（OOM）

**现象：** RTX 3060 6GB 报错 CUDA out of memory。

**处理：**

- `torch.float16` 推理
- `enable_attention_slicing()` + `enable_vae_slicing()` + `cpu_offload`
- `config.yaml` 默认 `low_vram: true`

---

## 8. 效果分析

根据 `outputs/batch/` 中的 10 张结果，可从以下角度分析（报告需附截图）：

1. 哪些诗意元素被正确表达（如「月」「雪」「瀑布」）
2. 哪些画面偏离预期（人物过多、构图偏写实、留白不足）
3. prompt 措辞对结果的影响
4. seed、steps、guidance 三组参数对比

微调后的对比结果见项目二 `outputs/comparison/` 目录。

---

## 9. 报告结构建议

1. 摘要  
2. 背景与目的  
3. 实验环境  
4. 算法原理（第 3 节）  
5. 系统设计与代码（第 4 节）  
6. 实验过程与结果（第 5 节 + 截图）  
7. 调试过程与优化（第 7 节）  
8. 效果分析与讨论（第 8 节）  
9. 总结与展望  
10. 参考文献  

---

## 10. 参考文献

1. Rombach R. et al. High-Resolution Image Synthesis with Latent Diffusion Models. CVPR, 2022.  
2. Ho J. et al. Denoising Diffusion Probabilistic Models. NeurIPS, 2020.  
3. Radford A. et al. Learning Transferable Visual Models From Natural Language Supervision. ICML, 2021.  
4. Hugging Face Diffusers 文档: https://huggingface.co/docs/diffusers  
