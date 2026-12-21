# MNIST CNN from Scratch · 图像分类对照实验

## 摘要

本项目使用 PyTorch 从零构建卷积神经网络（CNN），完成 MNIST 手写数字、Fashion-MNIST 服饰以及 CIFAR-10 彩色物体的十分类对照实验，覆盖数据预处理、网络训练、测试评估、可视化与误差分析的完整流程。

统一采用交叉熵、SGD 和 3 轮 CPU 训练设置，三组实验分别取得 **98.77%、89.52% 和 66.78%** 的测试准确率。学习与复现实验时，可以直接使用同一个 Python 训练入口切换数据集。

**[三个实验的完整操作指南（Windows、PowerShell 与 VS Code）](docs/experiment-run-guide.md)**

该指南提供已配置本机环境的现场演示命令、从新电脑下载安装依赖的步骤，以及三个数据集的结果查看方法。

## 目录

- [多数据集对照实验](#多数据集对照实验) · [三个实验操作指南](docs/experiment-run-guide.md)
- [项目背景与目标](#1-项目背景与目标) · [核心概念与算法原理](#2-核心概念与算法原理) · [技术路线](#3-技术路线)
- [环境配置与运行操作](#4-环境配置与运行操作) · [代码实现详解](#5-代码实现详解)
- [实验结果与运行记录](#6-实验结果与运行记录) · [项目复盘与延伸](#7-项目复盘与延伸)
- [项目目录与配置入口](#8-项目目录与配置入口) · [参考文档](#参考文档) · [本机现场演示](#本机现场演示已配置环境)
- 独立实验报告 · [Fashion-MNIST](docs/fashion-mnist.md) · [CIFAR-10](docs/cifar10.md)

## 多数据集对照实验

项目以 MNIST 手写数字分类为基线，进一步加入 Fashion-MNIST 服饰分类与 CIFAR-10 彩色物体分类，研究 CNN 在不同图像类别、分辨率及通道数量下的表现。三组实验均使用 SGD（学习率 0.01、动量 0.9）、交叉熵、训练批大小 64、随机种子 42、CPU 4 线程及 3 个 epoch，分别在各自的完整测试集上评估。

| 数据集 | 输入形状 | 训练 / 测试样本 | 参数量 | 第 3 轮 Loss | 测试准确率 |
| --- | --- | ---: | ---: | ---: | ---: |
| MNIST | `1 × 28 × 28` | 60,000 / 10,000 | 206,922 | 0.039680 | **98.77%** |
| [Fashion-MNIST 实验](docs/fashion-mnist.md) | `1 × 28 × 28` | 60,000 / 10,000 | 206,922 | 0.279820 | **89.52%** |
| [CIFAR-10 实验](docs/cifar10.md) | `3 × 32 × 32` | 50,000 / 10,000 | 268,650 | 0.886382 | **66.78%** |

<img src="assets/dataset_comparison.png" width="850" alt="三组 CNN 实验的训练损失曲线和最终测试准确率对比">

三组数据的平均训练 Loss 均随轮次下降。相同配置下，Fashion-MNIST 正确分类 8,952 张，CIFAR-10 正确分类 6,678 张。CIFAR-10 适配了三个输入通道与更大的展平特征层，每轮包含的训练样本数也有所差异，相关信息在各自的详细报告中完整记录。MNIST 在扩展后的代码上复跑，得到与原实验一致的 Loss、准确率和可视化结果。[MNIST 复跑日志](assets/mnist_rerun.log)

下列两份独立报告包含数据来源、网络结构、复现步骤、三轮训练曲线、真实样本图、十类别混淆矩阵和错误分析。

- [延伸实验一 · Fashion-MNIST 服饰识别](docs/fashion-mnist.md)
- [延伸实验二 · CIFAR-10 彩色物体识别](docs/cifar10.md)

完成本文第 4 节的环境配置后，可在仓库目录中运行两个扩展实验。

```powershell
.\.venv\Scripts\python.exe mnist_cnn.py --dataset fashion-mnist
.\.venv\Scripts\python.exe mnist_cnn.py --dataset cifar10
```

使用仓库中记录的三组实验日志重绘上方的对照图。

```powershell
.\.venv\Scripts\python.exe plot_comparison.py
```

以下章节继续展开原始 MNIST 实验的完整原理、实现及复现过程。

## 1. 项目背景与目标

手写数字识别是计算机视觉与光学字符识别（OCR）中的典型分类任务。即使表示同一个数字，不同书写者的笔画粗细、倾斜方向、形状与书写习惯也可能存在差异。模型需要从大量带标签的图像中归纳可用于识别的特征，并将这些特征应用到新的手写样本上。

MNIST 为这一问题提供了标准化的实验条件。每张图像为 28 × 28 像素的单通道灰度图，对应一个 0 至 9 的真实标签。训练集有 60,000 张图像，测试集有 10,000 张图像。较小的图像尺寸使完整训练可以在普通 CPU 环境中快速完成，适合研究卷积网络的基本机制，以及从数据到模型评估的完整深度学习工作流。

本项目的目标是建立一个结构清晰、结果可观察、过程可复现的数字分类模型，并回答三个问题。

- 如何将二维灰度图像转换成神经网络能够处理的数值张量？
- 卷积网络如何从图像中提取特征，并将其转化为十个类别的预测得分？
- 如何通过损失函数、梯度下降及独立测试集衡量模型的学习效果？

## 2. 核心概念与算法原理

### 2.1 监督学习与多分类

在 MNIST 中，一张图像是输入 `x`，其数字类别是目标 `y`。神经网络可以看作一个包含可训练参数的函数 `fθ(x)`。训练过程中，利用真实标签衡量预测误差，再调整参数 θ，使模型逐渐学习输入图像和类别之间的对应关系。

| 概念 | 在本项目中的含义 |
| --- | --- |
| 样本 | 一张 28 × 28 的手写数字图像 |
| 特征 | 输入像素以及 CNN 学习到的边缘、笔画与形状信息 |
| 标签 | 对应的真实数字，取值 0 至 9 |
| 模型参数 | 卷积核权重、全连接层权重及偏置，通过训练学习 |
| 超参数 | 学习率、批大小、网络通道数等实验开始前设置的配置 |

MNIST 属于十分类问题。对于单张输入，网络输出十个实数得分，记为 logits。得分最大的类别索引就是预测数字。

### 2.2 CNN 为什么适合图像识别？

图像的相邻像素具有空间关系，例如数字 8 的两个环、数字 7 的斜线。CNN 通过卷积核对局部像素进行运算，保留这些空间关系，并让同一个卷积核在图像的多个位置共享权重。随着网络加深，局部笔画特征可以组合成更复杂的形状特征。

本项目采用三类基本操作。

- **卷积（Conv2d）**。大小为 3 × 3 的卷积核在输入特征图上滑动，计算局部加权和。多个卷积核产生多个输出通道，不同通道可以学习不同的特征。
- **ReLU 激活函数**。计算 `max(0, x)`，引入非线性，让网络能够拟合较复杂的输入与类别关系。
- **最大池化（MaxPool2d）**。取局部区域中的最大值，减少特征图的空间尺寸。举例来说，一个像素块 `[[1, 3], [2, 0]]` 经过 2 × 2 最大池化后得到 `3`。

卷积与池化完成特征提取，最后的全连接层把提取出的特征映射到十个类别得分。

### 2.3 交叉熵、反向传播与 SGD

模型生成 logits 后，可以通过 Softmax 将这些得分转换为总和为 1 的概率分布。对于真实类别 `y`，交叉熵可表示为 `L = -ln(p_y)`，其中 `p_y` 是模型分给真实类别的概率。真实类别的概率越高，该样本的交叉熵越小。

例如，真实类别的概率为 0.9 时，交叉熵约为 0.105。概率为 0.1 时，交叉熵约为 2.303。该性质使模型能够根据预测与真实标签的差异形成优化信号。

PyTorch 的 `nn.CrossEntropyLoss` 接收原始 logits 和整数类别标签，在内部完成等价于 LogSoftmax 与负对数似然损失的计算。本项目将网络最后一层输出直接传入损失函数。

`loss.backward()` 利用自动微分计算损失对模型参数的梯度。随机梯度下降（SGD）根据当前小批次的梯度调整模型参数，学习率控制更新的幅度，动量则综合历史梯度方向。本项目使用学习率 0.01、动量 0.9 的 SGD。

## 3. 技术路线

整个实验按照数据准备、模型训练和独立评估的顺序推进。训练集提供学习信息，测试集在模型训练完成后提供最终识别准确率。

```mermaid
flowchart TD
    A["MNIST 原始图像与标签"] --> B["训练集 · 60,000 张"]
    A --> C["测试集 · 10,000 张"]
    B --> D["ToTensor + Normalize<br/>DataLoader · batch 64"]
    C --> E["ToTensor + Normalize<br/>DataLoader · batch 1000"]
    B --> F["随机抽样 · 9 张图像"]
    D --> G["CNN 前向传播"]
    G --> H["交叉熵 + 反向传播 + SGD"]
    H -->|"共 3 个 epoch"| I["完成训练"]
    H --> J["记录平均 Loss · 绘制曲线"]
    I --> K["model.eval + torch.no_grad"]
    E --> K
    K --> L["统计预测结果 · Accuracy"]
```

核心实现集中在 `mnist_cnn.py`，按照职责组织成以下模块。

| 函数或类 | 作用 |
| --- | --- |
| `main()` | 设置随机种子、加载数据、初始化网络并调度完整实验 |
| `MnistCNN` | 定义卷积、池化、全连接层及前向传播 |
| `save_training_samples()` | 抽取 9 张训练图像并保存为可视化网格 |
| `training_channel_stats()` | 在扩展实验中从训练图像计算各通道的标准化参数 |
| `train_epoch()` | 完成一轮训练，返回样本加权平均损失 |
| `save_loss_curve()` | 绘制三轮训练的 Loss 曲线 |
| `evaluate()` | 逐批预测完整测试集，统计正确数与总数，并支持混淆矩阵统计 |
| `save_confusion_matrix()` | 为 Fashion-MNIST 与 CIFAR-10 输出十分类混淆矩阵 |

完整实现见 [mnist_cnn.py](mnist_cnn.py)。

## 4. 环境配置与运行操作

以下是从获取仓库到完成一次训练的 Windows PowerShell 操作流程。实验版本与已验证的 CPU 环境一致。

### 步骤 1 · 检查 Python 和 Git

```powershell
py -3.12 --version
git --version
```

Python 需准备 3.12 版本。如果系统使用 `python` 命令直接启动 Python，可以用 `python --version` 确认版本，并在创建虚拟环境时使用该解释器。

### 步骤 2 · 下载项目

```powershell
git clone https://github.com/ThreshoLdnnis/mnist-cnn-from-scratch.git
cd mnist-cnn-from-scratch
```

终端当前目录应为克隆得到的 `mnist-cnn-from-scratch` 项目目录，其中包含入口文件 `mnist_cnn.py`。

### 步骤 3 · 创建独立的 Python 环境

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip --version
```

`.venv` 是本项目的独立 Python 环境。之后使用其 `Scripts\python.exe` 安装依赖和运行脚本，pip 会把所需库安装到同一个环境中，确保代码运行时能找到它们。

### 步骤 4 · 安装 PyTorch 与相关依赖

先安装相互匹配的 CPU 版 PyTorch 和 torchvision，再安装绘图库。

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install matplotlib==3.10.8
```

| 依赖库 | 版本 | 用途 |
| --- | --- | --- |
| PyTorch (`torch`) | 2.9.1+cpu | 张量计算、神经网络、自动微分与优化器 |
| torchvision | 0.24.1+cpu | MNIST 数据下载与图像预处理 |
| Matplotlib | 3.10.8 | 生成样本网格和训练 Loss 曲线 |

CPU 软件包由上述 `--index-url` 指定的 PyTorch 官方索引提供。安装完成后，可以执行一次导入测试。

```powershell
.\.venv\Scripts\python.exe -c "import torch, torchvision, matplotlib; print(torch.__version__, torchvision.__version__, matplotlib.__version__)"
```

在记录的实验环境中，输出为 `2.9.1+cpu 0.24.1+cpu 3.10.8`，表明所需的库能够正常导入。若需要其他操作系统或计算平台的安装命令，请参考 [PyTorch 官方版本说明](https://pytorch.org/get-started/previous-versions/#v291)。

### 步骤 5 · 运行完整训练

```powershell
.\.venv\Scripts\python.exe mnist_cnn.py
```

首次执行会通过 torchvision 下载并解压 MNIST 到 `data/MNIST/raw/`。下载完成后，程序自动打印运行环境、样本数量、网络结构和参数总量，然后依次完成三个 epoch，最后读取 10,000 张测试图像计算准确率。

如果已经有 MNIST 缓存，可以使用 `--data-dir` 指定它的位置，同时通过 `--output-dir` 控制生成图片的位置。数据目录应当包含 `MNIST/` 子目录。

```powershell
.\.venv\Scripts\python.exe mnist_cnn.py --data-dir .\data --output-dir .\figures
```

再次运行时，torchvision 会复用现有的数据文件。脚本采用 Matplotlib 的 Agg 后端将可视化写为 PNG 图片。

### 步骤 6 · 查看生成结果

```powershell
Get-ChildItem .\figures
Invoke-Item .\figures\training_samples.png
Invoke-Item .\figures\training_loss.png
```

默认输出目录中的 `training_samples.png` 用于检查图像与标签，`training_loss.png` 用于观察训练过程。终端的 `Test accuracy` 一行提供最终测试准确率、正确分类数和测试样本总数。

## 5. 代码实现详解

### 5.1 数据加载、标准化与可视化

MNIST 图像通过 `transforms.ToTensor()` 转换为像素值在 `[0, 1]` 范围内的张量。随后使用均值 0.1307 和标准差 0.3081 做标准化，公式为 `z = (x - 0.1307) / 0.3081`。模型训练和测试都使用同样的变换，使两部分图像输入具有一致的数值尺度。

选择 MNIST 时，`mean` 和 `std` 使用原实验的单通道标准化参数。源码中的主要数据变换如下。

```python
mean, std = (MNIST_MEAN,), (MNIST_STD,)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])
```

数据加载器将多个图像组成一个小批次。训练集设置 `shuffle=True`，使一轮训练内的样本按照随机顺序进入模型。测试集设置 `shuffle=False`，便于按数据集原有顺序完成预测。

| 集合 | 样本数量 | Batch size | 常规批次图像张量形状 | Shuffle |
| --- | ---: | ---: | --- | --- |
| 训练集 | 60,000 | 64 | `[64, 1, 28, 28]` | `True` |
| 测试集 | 10,000 | 1,000 | `[1000, 1, 28, 28]` | `False` |

张量维度分别代表批大小、通道数、图像高度和宽度。训练标签是形状为 `[64]` 的类别索引张量，最后一个训练批次含 32 个样本。

为了确认数据和标签的对应关系，程序使用固定随机种子从训练集无放回抽取 9 张图像。绘制时把标准化的张量还原至 `[0, 1]` 灰度范围，并将真实标签放在图像上方。

<img src="assets/training_samples.png" width="520" alt="MNIST 训练集随机抽取的九张灰度图像与真实数字标签">

*图 1 · 一次真实运行生成的训练样本可视化。标签依次为 6、7、6、9、4、2、1、3、8。*

### 5.2 从像素到类别的网络结构

`MnistCNN` 使用两组卷积块和两层全连接层。3 × 3 卷积采用步幅 1、填充 1，因此空间尺寸保持不变。每次 2 × 2 最大池化把高和宽各减半，最终留下 32 张 7 × 7 的特征图。

```mermaid
flowchart TD
    A["输入图像<br/>1 × 28 × 28"] --> B["Conv2d 1→16 · ReLU · MaxPool<br/>16 × 14 × 14"]
    B --> C["Conv2d 16→32 · ReLU · MaxPool<br/>32 × 7 × 7"]
    C --> D["Flatten<br/>1,568 个特征"]
    D --> E["Linear · ReLU<br/>128 个隐藏特征"]
    E --> F["Linear<br/>10 个 logits"]
    F --> G["argmax · 预测数字 0–9"]
```

下表追踪单张图像在网络中的形状变化，并列出每一层实际包含的可训练参数。卷积和全连接层均包含偏置。

| 网络阶段 | 输出形状 | 可训练参数 |
| --- | --- | ---: |
| 输入 | `1 × 28 × 28` | 0 |
| `Conv2d(1, 16, 3, padding=1)` | `16 × 28 × 28` | 160 |
| ReLU + MaxPool2d(2) | `16 × 14 × 14` | 0 |
| `Conv2d(16, 32, 3, padding=1)` | `32 × 14 × 14` | 4,640 |
| ReLU + MaxPool2d(2) | `32 × 7 × 7` | 0 |
| Flatten | `1568` | 0 |
| Linear(1568, 128) + ReLU | `128` | 200,832 |
| Linear(128, 10) | `10` | 1,290 |
| **合计** | | **206,922** |

以第二个卷积层为例，32 个输出通道各自需要处理 16 个输入通道，每个通道对应 3 × 3 的核权重，再加一个偏置。因此共有 `32 × (16 × 3 × 3 + 1) = 4,640` 个参数。

第二次池化后，特征数为 `32 × 7 × 7 = 1568`。连接到 128 个隐藏神经元的全连接层包含 `1568 × 128 + 128 = 200,832` 个参数，占该网络参数量的主要部分。

### 5.3 训练循环与损失记录

本项目将训练预算设置为 3 个 epoch，每轮遍历全部 60,000 张训练图像。

| 实验配置 | 取值 |
| --- | --- |
| 随机种子 | 42 |
| Epochs | 3 |
| 训练 Batch size | 64 |
| 损失函数 | `nn.CrossEntropyLoss()` |
| 优化器 | `optim.SGD` |
| 学习率 | 0.01 |
| 动量 | 0.9 |
| 设备 | CPU，最多 4 个 PyTorch 计算线程 |

`train_epoch()` 函数中的核心训练操作如下。

```python
model.train()
for images, labels in loader:
    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    loss = criterion(logits, labels)
    loss.backward()
    optimizer.step()
```

每进入一个小批次，就依次完成五个操作。

1. **清空梯度**。通过 `zero_grad()` 清理上一个批次留下的参数梯度。
2. **前向传播**。`model(images)` 计算一批图像的十个类别得分。
3. **计算损失**。将 logits 与真实标签交给交叉熵，得到该批次的平均分类损失。
4. **反向传播**。`loss.backward()` 沿计算图求出损失关于每个可训练参数的梯度。
5. **更新参数**。`optimizer.step()` 根据梯度和 SGD 动量更新已有的权重及偏置。

一个 epoch 包含 938 个批次，其中前 937 批各有 64 张图像，最后一批有 32 张。完整三轮共执行 2,814 次参数更新。

程序统计每批损失时，先用该批的平均 Loss 乘以实际样本数，再对全部批次求和并除以该轮样本总数。这样每张图像在 epoch 平均损失中具有相同权重。

### 5.4 测试阶段与准确率计算

`evaluate()` 在 `model.eval()` 模式和 `torch.no_grad()` 上下文中遍历完整测试集。`model.eval()` 设置网络的评估模式，`torch.no_grad()` 禁用梯度记录，从而降低评估的计算图开销。

```python
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in loader:
        predictions = model(images).argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
```

`argmax(dim=1)` 在每个样本的十个得分中找出最大值对应的类别索引。将预测类别与真实标签逐个比较，即可统计预测正确的图像数量。

最终指标为测试准确率（Accuracy）= 正确分类数 ÷ 测试样本数 × 100%。

## 6. 实验结果与运行记录

记录的实验平台为 Windows、AMD Ryzen 7 5800H、Python 3.12.14、PyTorch 2.9.1+cpu、torchvision 0.24.1+cpu。训练阶段使用 4 个 CPU 计算线程。

### 6.1 训练 Loss 变化

| Epoch | 平均训练 Loss | 训练耗时 |
| ---: | ---: | ---: |
| 1 | 0.224010 | 16.6 s |
| 2 | 0.055848 | 16.2 s |
| 3 | 0.039680 | 16.2 s |

<img src="assets/training_loss.png" width="730" alt="训练损失随三个 epoch 从 0.2240 下降至 0.0558 和 0.0397">

*图 2 · 样本数加权的训练交叉熵曲线。横轴为训练轮次，纵轴为该轮平均训练 Loss。*

从第一轮到第三轮，平均 Loss 下降约 82.29%。第一轮到第二轮降幅最明显，之后继续下降，这反映了当前配置下模型对训练数据的拟合逐步改善。三轮训练耗时合计约 49 秒，具体速度随硬件、线程设置及系统负载变化。

### 6.2 测试结果

| 指标 | 实测值 |
| --- | ---: |
| 测试样本总数 | 10,000 |
| 预测正确数 | 9,877 |
| 预测错误数 | 123 |
| **Accuracy** | **98.77%** |
| 错误率 | 1.23% |

最终准确率来自训练结束后对完整 MNIST 测试集的一次评估，计算过程为 `9877 / 10000 × 100% = 98.77%`。这是衡量已训练模型对该测试集识别效果的指标。

<img src="assets/training_run.jpg" width="850" alt="真实运行日志窗口，包含运行环境、网络结构、三轮训练记录和 98.77% 的测试准确率">

*图 3 · 实验标准输出截图。其中包含完整网络结构、206,922 个参数、各轮 Loss 和最终测试结果。*

## 7. 项目复盘与延伸

### 7.1 对当前结果的理解

本项目已经完成从原始数据处理到独立测试集评估的闭环。两层卷积与两次池化建立了空间特征提取过程，两层全连接层则完成特征到类别得分的映射。实际训练表明，该配置能够在较短的 CPU 训练时间内得到较高的 MNIST 测试准确率。

在同一环境和固定种子设置下，后续复跑得到相同的三轮 Loss 及 98.77% 的准确率。随机种子有助于控制初始化、训练集打乱和图像抽样的随机性。PyTorch 版本、计算设备和执行环境变化时，具体结果也可能发生变化。

Loss 和 Accuracy 分别反映模型训练与评估的不同侧面。交叉熵同时关注类别得分和分配给正确类别的概率，准确率则统计最终预测类别是否正确。因此，观察模型的学习过程时可以结合损失变化、验证集表现和最终测试指标进行分析。

### 7.2 进一步的实验方向

现有结果与代码构成了一套可用于后续比较的 CNN 基线。两个延伸实验已经加入多数据集测试及十类别混淆矩阵，还可以围绕以下方向继续开展研究。

| 研究方向 | 实验方案 | 对比指标 |
| --- | --- | --- |
| 网络结构 | 比较全连接网络、单卷积网络、双卷积 CNN，研究空间特征提取的影响 | 验证准确率、参数量、训练时间 |
| 优化方法 | 固定网络与数据，分别研究学习率、Batch size、动量或 Adam 的影响 | Loss 曲线、验证准确率、收敛速度 |
| 错误分析 | 在混淆矩阵的基础上进一步展示误分类图像，比较不同模型的易混淆类别 | 各类别召回率、误分类分布 |
| 鲁棒性 | 在可控的旋转、平移或噪声条件下构造输入，再评估分类效果 | 扰动强度与准确率的关系 |
| 模型部署 | 保存 `state_dict()`，加载权重并扩展单图预测接口 | 模型大小、单张图片推理耗时 |

如果继续调参，可以先从 60,000 张训练图像中划分出固定的验证集，在相同划分和训练预算下对比不同配置。选定最终配置后，再使用保留的 10,000 张测试图像进行最终评估。多次随机种子实验还可以提供均值和波动范围，从而更全面地判断一种改进是否稳定有效。

## 8. 项目目录与配置入口

```text
mnist-cnn-from-scratch/
├── mnist_cnn.py            # 完整训练与评估入口
├── plot_comparison.py      # 根据三组实际日志重绘对照图
├── README.md               # 项目说明与复现指南
├── .gitignore
├── docs/                   # 实验操作指南与延伸实验报告
│   ├── experiment-run-guide.md
│   ├── fashion-mnist.md
│   └── cifar10.md
├── assets/                 # 仓库中的实验记录
│   ├── training_samples.png
│   ├── training_loss.png
│   ├── training_run.jpg
│   ├── mnist_rerun.log
│   ├── dataset_comparison.png
│   ├── fashion-mnist/     # 样本图、Loss 曲线、混淆矩阵与日志
│   └── cifar10/           # 样本图、Loss 曲线、混淆矩阵与日志
├── data/                   # 运行时创建的三个数据集缓存
└── figures/                # 运行时生成的可视化（扩展实验使用各自子目录）
```

可以通过入口文件的 `SEED`、`EPOCHS`、`TRAIN_BATCH_SIZE`、`LEARNING_RATE` 和 `MOMENTUM` 等常量调整实验设置。运行参数 `--dataset` 支持 `mnist`（默认）、`fashion-mnist` 和 `cifar10`。`--data-dir` 与 `--output-dir` 控制缓存目录和图表输出目录。

```powershell
.\.venv\Scripts\python.exe mnist_cnn.py --help
```

## 参考文档

- CPU 环境配置与框架版本配对。[PyTorch 官方版本说明](https://pytorch.org/get-started/previous-versions/#v291)
- MNIST 数据加载、目录与类别标签。[Torchvision MNIST API](https://docs.pytorch.org/vision/0.24/generated/torchvision.datasets.MNIST.html)
- 服饰图像分类数据。[Fashion-MNIST 官方仓库](https://github.com/zalandoresearch/fashion-mnist)
- RGB 物体图像分类数据。[CIFAR 官方站点](https://www.cs.toronto.edu/~kriz/cifar.html)
- 卷积参数与特征图尺寸计算。[PyTorch Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)
- logits、类别标签与损失计算。[PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
- SGD、学习率和动量的实现。[PyTorch SGD](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html)
- 随机种子、版本与跨设备复现条件。[PyTorch Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)

## 本机现场演示（已配置环境）

以下操作适用于已在本机配置 PyTorch CPU 虚拟环境并缓存 MNIST 数据的演示环境。

### 第一步：打开终端

任选一种方式：

- 在 Windows 开始菜单搜索并打开 **PowerShell**。
- 在 VS Code 中点击 **终端 → 新建终端**。

### 第二步：进入项目目录

复制以下命令，按回车：

```powershell
cd "C:\Users\ASUS\Documents\ChatGPT\计算机实践"
```

### 第三步：运行神经网络

复制下面这一整行命令，按回车：

```powershell
.\tmp\mnist-env\Scripts\python.exe .\mnist-cnn-from-scratch\mnist_cnn.py --data-dir .\tmp\mnist-run\data --output-dir .\tmp\mnist-run\demo-figures
```

程序会自动加载数据、打印 CNN 模型结构、训练 3 轮并测试模型。

等待约一分钟，预计会看到以下结果：

```text
Epoch 1/3 | Mean training loss: 0.224010
Epoch 2/3 | Mean training loss: 0.055848
Epoch 3/3 | Mean training loss: 0.039680
Test accuracy: 98.77% (9,877/10,000 correct)
```

### 第四步：展示实验图表

训练结束后，在同一个终端输入：

```powershell
explorer ".\tmp\mnist-run\demo-figures"
```

系统会打开图表所在的文件夹，里面有两张图片：

- `training_samples.png`：9 张手写数字样本及真实标签。
- `training_loss.png`：3 轮训练的损失变化曲线。
