# LeWM Tworoom 复现笔记

基于官方 [LeWorldModel (LeWM)](https://github.com/lucas-maes/le-wm) 在 **TwoRoom** 任务上的本地训练与评估记录。

上游论文：[LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels](https://arxiv.org/abs/2603.19312)  
官方代码：[lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) · 数据与预训练权重：[Hugging Face Collection](https://huggingface.co/collections/quentinll/lewm)

---

## 本仓库做了什么

- 使用官方 `tworoom` 数据集完成本地训练（计划 100 epoch，已跑到约 **76** 轮并持续存盘）。
- 使用自训权重完成评估（eval），在 50 个评估回合上得到 **success_rate = 90.0%**。
- 对照：同环境官方预训练权重评估约为 **86%**。

| 项目 | 说明 |
|------|------|
| 任务 | TwoRoom（`swm/TwoRoom-v1`） |
| 自训权重 | `weights_epoch_76.pt`（约 69MB / 每个 epoch） |
| 已完成 eval 的权重 | `weights_epoch_75.pt` |
| Eval 成功率 | **90.0%**（50 episodes） |
| 规划器 | CEM（`num_samples=300`, `n_steps=30`） |

---

## 权重太大，无法上传 GitHub

训练会产生大量 checkpoint（每个 epoch 约 **69MB**，多轮累计可达数 GB），数据集 `tworoom.h5` 约 **12GB**。  
**GitHub 单文件限制约 100MB，仓库也不适合托管大模型与大数据**，因此本仓库 **不包含**：

- `*.pt` / `*_object.ckpt` 等模型权重  
- `*.h5` 训练/评估数据  
- 评估视频 `env_*.mp4`  

请自行从官方 Hugging Face 下载数据与官方权重，或在本地按下方步骤训练得到权重。

本地权重路径示例（相对 `$STABLEWM_HOME`，不会提交到 Git）：

```text
$STABLEWM_HOME/checkpoints/lewm/weights_epoch_76.pt
$STABLEWM_HOME/checkpoints/lewm/weights_epoch_75.pt
$STABLEWM_HOME/datasets/tworoom.h5
```

建议在 `.gitignore` 中忽略：

```gitignore
**/*.pt
**/*.ckpt
**/*.h5
**/checkpoints/
**/datasets/
**/*.mp4
**/.cache/
```

---

## 环境与依赖注意

```bash
# 示例：conda 环境
conda activate lewm
cd lewm   # 本仓库中的官方代码目录
```

安装参考官方 README：`stable-worldmodel[train,env]`、`stable-pretraining` 等。

实务中踩过的坑：

1. **`box2d-py` 编译需要 `swig`**：`sudo apt install swig build-essential python3-dev`
2. **HDF5 需要 `hdf5plugin`**：`pip install hdf5plugin h5py`
3. **`transformers` 建议 4.x**（5.x 的 ViT 参数名与官方 `weights.pt` 不兼容）：  
   `pip install "transformers>=4.40,<5"`
4. 数据与权重根目录需设置：

```bash
export STABLEWM_HOME=/path/to/your/storage
```

目录约定（`stable-worldmodel` 0.1.x）：

```text
$STABLEWM_HOME/
  datasets/tworoom.h5
  checkpoints/lewm/
    config.json
    weights.pt                 # 官方（可选）
    weights_epoch_XX.pt        # 自训
```

---

## 数据

从 Hugging Face 下载 tworoom 数据并解压，例如：

```bash
# 按官方说明下载后
tar --zstd -xvf tworoom.tar.zst
mkdir -p "$STABLEWM_HOME/datasets"
# 将 tworoom.h5 放到 $STABLEWM_HOME/datasets/tworoom.h5
```

官方数据集：[quentinll/lewm-tworooms](https://huggingface.co/datasets/quentinll/lewm-tworooms)

---

## 训练

```bash
export STABLEWM_HOME=/path/to/your/storage
cd lewm

# 可选：在 config/train/launcher/local.yaml 打开 wandb
# wandb.enabled: True
# wandb.config.entity / project 改成自己的

python train.py data=tworoom
```

权重会写到：

```text
$STABLEWM_HOME/checkpoints/lewm/weights_epoch_<N>.pt
```

同目录需保留训练生成的 `config.json`，评估加载时会用到。

---

## 评估（Eval）

目录内若有多个 `.pt`，必须指定具体文件，否则会 ambiguous：

```bash
export STABLEWM_HOME=/path/to/your/storage
cd lewm

# 自训权重（本仓库记录的一次评估）
python eval.py --config-name=tworoom.yaml policy=lewm/weights_epoch_75.pt

# 若要用第 76 轮
# python eval.py --config-name=tworoom.yaml policy=lewm/weights_epoch_76.pt

# 官方预训练权重（对照）
# python eval.py --config-name=tworoom.yaml policy=lewm/weights.pt
```

### 评估结果摘要

**自训 `weights_epoch_75.pt`：**

```text
success_rate: 90.0
num_eval: 50
evaluation_time: ~59.4 s
```

结果文件示例：`$STABLEWM_HOME/lewm/tworoom_results.txt`  
评估视频会生成在 `$STABLEWM_HOME/` 下（如 `env_0.mp4` …），体积较大，同样不上传 GitHub。

---

## 参考命令速查

```bash
export STABLEWM_HOME=/path/to/your/storage
cd lewm

# 训练
python train.py data=tworoom

# 评估自训权重
python eval.py --config-name=tworoom.yaml policy=lewm/weights_epoch_75.pt
```

---

## 致谢

本复现基于 LeWM 作者开源实现与数据：

```text
@article{maes_lelidec2026lewm,
  title={LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author={Maes, Lucas and Le Lidec, Quentin and Scieur, Damien and LeCun, Yann and Balestriero, Randall},
  journal={arXiv preprint},
  year={2026}
}
```

代码与配置以官方仓库为准；本 README 仅记录本地训练/评估过程与注意点。
