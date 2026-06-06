# Stable Diffusion v1.5 文生图复现

课程实验项目一：部署 SD v1.5，实现古诗意境到图像的生成。

## 环境

- Python 3.10，PyTorch 2.x（CUDA）
- GPU 显存建议 ≥ 6GB

## 安装与下载

```bash
conda activate DL310
cd project1_reproduce
pip install -r requirements.txt
python download_model.py
python download_model.py --check
```

## 怎么运行

### 单张生成（PyCharm 直接运行 generate.py）

编辑 `config.yaml`：

```yaml
generation:
  poem: 静夜思      # 改成其他诗名即可，见 poetry_prompts.csv
  seed: 42          # 42=固定结果；-1=每次随机
```

保存后，在 PyCharm 中运行 `generate.py`。

可选诗名：静夜思、山居秋暝、使至塞上、绝句、江雪、望庐山瀑布、枫桥夜泊、饮湖上初晴后雨、登鹳雀楼、早发白帝城。

### 命令行

```bash
# 指定诗名
python generate.py --poem 江雪 --seed 42 --low-vram

# 固定复现 vs 随机
python generate.py --poem 静夜思 --seed 42 --low-vram
python generate.py --poem 静夜思 --random --low-vram

# 自定义 prompt
python generate.py --title 测试 --prompt "Chinese ink wash painting, ..." --seed 42 --low-vram

# 批量 10 首
python run_batch.py
```

### PyCharm 传参（可选）

Run → Edit Configurations → Parameters：

```
--poem 枫桥夜泊 --seed 42 --low-vram
```

## 输出说明

- 图片保存在 `outputs/`，文件名形如 `静夜思_20260605_120000.png`
- 同名 `.json` 记录诗名、原诗、prompt、seed
- 批量结果在 `outputs/batch/`

## 项目文件

| 文件 | 说明 |
|------|------|
| `config.yaml` | 模型路径、默认诗名、seed 等 |
| `download_model.py` | 下载模型权重 |
| `generate.py` | 主程序 |
| `run_batch.py` | 批量生成入口 |
| `demo_diffusion_steps.py` | 分步演示扩散过程 |
| `prompts/poetry_prompts.csv` | 10 首古诗及英文 prompt |
| `EXPERIMENT_REPORT.md` | 实验报告参考 |

## 常见问题

**Q: 每次输出都是同一张图？**  
检查 `seed`：固定用 `42`，随机用 `-1` 或加 `--random`。

**Q: 输出总是《示例》或不知道是哪首诗？**  
在 `config.yaml` 设置 `poem: 静夜思`，不要用旧的 `title: 示例`。

**Q: PyCharm 不能运行 .bat？**  
请运行 `generate.py` 或 `run_batch.py`。

**Q: 显存不足？**  
`config.yaml` 中保持 `low_vram: true`，或命令行加 `--low-vram`。

## 实验报告

见 [EXPERIMENT_REPORT.md](./EXPERIMENT_REPORT.md)。
