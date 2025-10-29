# Fashion MNIST DCGAN

该项目实现了一个在 [Fashion MNIST](https://github.com/zalandoresearch/fashion-mnist) 数据集上训练的深度卷积生成对抗网络（DCGAN）。

## 环境准备

1. 建议使用 Python 3.10+
2. 安装依赖：

```bash
pip install -r requirements.txt
```

如果本地环境拥有 GPU 并正确安装了 CUDA，对应的 PyTorch 轮子也会自动启用 GPU 加速。

## 运行训练

```bash
python train_dcgan.py \
    --epochs 50 \
    --batch-size 128 \
    --latent-dim 100 \
    --output-dir outputs
```

### 常用参数

- `--epochs`: 训练轮数（默认 50）
- `--batch-size`: mini-batch 大小（默认 128）
- `--latent-dim`: 生成器输入噪声向量长度（默认 100）
- `--learning-rate`: Adam 学习率（默认 2e-4）
- `--beta1` / `--beta2`: Adam 超参数（默认 0.5 / 0.999）
- `--sample-every`: 每经过多少个 epoch 生成并保存一次样本图像（默认 5）
- `--data-root`: Fashion MNIST 数据下载与缓存目录（默认 `./data`）
- `--output-dir`: 日志、模型与样本输出目录（默认 `./outputs`）
- `--num-workers`: DataLoader 线程数（默认 4）
- `--seed`: 随机种子（默认 42）

执行脚本后，程序会自动下载 Fashion MNIST 数据集并开始训练。控制台会实时输出训练进度和损失信息。

## 训练产物

训练过程中会在 `outputs/`（或自定义目录）下生成以下内容：

- `samples/`: 每个采样周期生成的图像栅格，可直观观察生成质量的演进
- `models/`: 保存的模型权重，包括 `generator_final.pth` 和 `dcgan_checkpoint.pth`
- `tensorboard/`: TensorBoard 日志文件，记录损失曲线与样本图像
- `training.log`: 文本格式的训练日志

使用 TensorBoard 可视化训练过程（需先安装 `tensorboard`）：

```bash
tensorboard --logdir outputs/tensorboard
```

## 目录结构

```
.
├── README.md
├── requirements.txt
├── train_dcgan.py
└── .gitignore
```

## 参考资料

- [DCGAN 原始论文](https://arxiv.org/abs/1511.06434)
- [PyTorch DCGAN 官方教程](https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html)
