# MNIST CNN from Scratch神经网络

用 PyTorch 实现一个手写数字分类器。项目从随机初始化开始训练卷积神经网络，输入一张 **28 × 28 的灰度图像**，输出其属于数字 **0 至 9** 的得分。一个 Python 脚本串起数据下载、样本可视化、训练和测试，可以在 CPU 上完整运行。

记录的一次 CPU 实验使用 60,000 张图像训练 3 轮，在另外 10,000 张图像上得到 **98.77% 的测试准确率**。

## 快速开始

以下命令在 Windows PowerShell 中执行，需要 Git 与 Python 3.12。版本与记录的实验环境一致。

```powershell
git clone https://github.com/ThreshoLdnnis/mnist-cnn-from-scratch.git
cd mnist-cnn-from-scratch

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install matplotlib==3.10.8

.\.venv\Scripts\python.exe mnist_cnn.py
```

首次运行会通过 torchvision 下载 MNIST 并缓存至 `data/`。再次运行可以复用这份缓存。训练完成后，终端打印各轮的平均 Loss 和最终测试准确率，`figures/` 中会生成 `training_samples.png` 与 `training_loss.png`。

已有 MNIST 缓存时，可以通过参数指定缓存目录与图片保存目录。`--data-dir` 应指向包含 `MNIST/` 子目录的上一级目录。

```powershell
.\.venv\Scripts\python.exe mnist_cnn.py --data-dir .\data --output-dir .\figures
```

## 数据准备

项目使用 `torchvision.datasets.MNIST` 加载官方训练集和测试集。训练加载器的批大小为 64，每轮重新打乱样本。测试加载器的批大小为 1,000，按数据集顺序读取。

每张图像经过 `ToTensor` 转为形状为 `1 × 28 × 28`、像素值在 `[0, 1]` 的浮点张量，再应用 `Normalize((0.1307,), (0.3081,))`。这一步对每个像素减去均值 0.1307，再除以标准差 0.3081。标签使用 0 至 9 的整数类别索引。

下图展示脚本从训练集随机无放回抽取的 9 张图像，标题为真实标签。绘图时将张量还原至 `[0, 1]` 灰度范围。

<img src="assets/training_samples.png" width="480" alt="随机抽取的九张 MNIST 训练图像，真实标签依次是 6、7、6、9、4、2、1、3、8">

## 网络结构

`MnistCNN` 由两组卷积、激活和池化操作，以及两层全连接层组成。3 × 3 卷积以步幅 1 和填充 1 保持空间尺寸，随后最大池化将高和宽各减半。第二次池化的输出展平为 1,568 个特征，最终映射到 10 个类别得分。

| 阶段 | 操作 | 单样本输出 | 可训练参数 |
| --- | --- | --- | ---: |
| 输入 | 标准化的灰度图像 | `1 × 28 × 28` | 0 |
| 卷积块 1 | `Conv2d(1, 16, 3)` → `ReLU` → `MaxPool2d(2)` | `16 × 14 × 14` | 160 |
| 卷积块 2 | `Conv2d(16, 32, 3)` → `ReLU` → `MaxPool2d(2)` | `32 × 7 × 7` | 4,640 |
| 特征汇总 | `Flatten` → `Linear(1568, 128)` → `ReLU` | `128` | 200,832 |
| 分类输出 | `Linear(128, 10)` | `10` | 1,290 |
| **合计** | | | **206,922** |

模型输出的是 logits。交叉熵接收一个形状为 `[批大小, 10]` 的得分张量和一个形状为 `[批大小]` 的标签张量。预测类别由 `argmax(dim=1)` 选出。

## 训练与评估

每批训练依次执行 `zero_grad` 清空梯度、前向计算、`CrossEntropyLoss` 计算分类损失、`backward` 反向传播和 `optimizer.step` 更新参数。每轮的平均 Loss 用各批实际样本数加权，使最后一个较小的批次按其样本数计入均值。

| 配置 | 取值 |
| --- | --- |
| 优化器 | `SGD` |
| 学习率 / 动量 | `0.01` / `0.9` |
| 训练轮数 | `3` |
| 随机种子 | `42`，用于模型初始化、训练集打乱和可视化抽样 |
| 运行设备 | CPU，最多使用 4 个 PyTorch 计算线程 |

训练结束后，评估使用 `model.eval()` 切换模型模式，并在 `torch.no_grad()` 中遍历完整测试集。每张图像的预测为得分最高的类别，最终准确率为预测正确数除以测试集样本数。

## 实测结果

下表记录自 Windows、AMD Ryzen 7 5800H、Python 3.12.14、PyTorch 2.9.1+cpu 和 torchvision 0.24.1+cpu 的一次运行。耗时只计每轮训练，随硬件和系统负载变化。

| Epoch | 平均训练 Loss | 训练耗时 |
| ---: | ---: | ---: |
| 1 | 0.224010 | 16.6 s |
| 2 | 0.055848 | 16.2 s |
| 3 | 0.039680 | 16.2 s |

<img src="assets/training_loss.png" width="680" alt="三轮平均训练损失从 0.2240 下降到 0.0558，再下降到 0.0397">

最终预测正确 **9,877 张**，误分类 **123 张**。准确率为 `9,877 ÷ 10,000 = 98.77%`，对应此次运行的 MNIST 测试集。[查看完整运行输出截图](assets/training_run.jpg)

## 项目文件

| 路径 | 内容 |
| --- | --- |
| [`mnist_cnn.py`](mnist_cnn.py) | 数据加载、模型定义、训练循环、测试和绘图 |
| [`assets/`](assets/) | 记录实验的样本图、Loss 曲线和运行截图 |
| `data/` | 首次运行后创建的本地 MNIST 缓存 |
| `figures/` | 本次运行生成的图表，可通过 `--output-dir` 修改 |

## 参考文档

- PyTorch CPU 版本与 torchvision 配对安装命令见 [PyTorch 官方版本说明](https://pytorch.org/get-started/previous-versions/#v291)。
- 数据下载、缓存和标签接口见 [Torchvision MNIST 文档](https://docs.pytorch.org/vision/0.24/generated/torchvision.datasets.MNIST.html)。
