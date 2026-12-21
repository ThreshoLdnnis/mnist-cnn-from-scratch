# 三个 CNN 图像分类实验 · 操作指南

[返回项目主页](../README.md)

本指南覆盖 MNIST 手写数字、Fashion-MNIST 服饰和 CIFAR-10 彩色物体的完整训练与测试流程。三个实验共用 `mnist_cnn.py` 作为运行入口，通过 `--dataset` 选择不同数据集。

| 实验 | `--dataset` 参数 | 记录的训练时间 | 实测测试准确率 |
| --- | --- | ---: | ---: |
| MNIST | `mnist` | 约 57 秒 | 98.77% |
| Fashion-MNIST | `fashion-mnist` | 约 56 秒 | 89.52% |
| CIFAR-10 | `cifar10` | 约 134 秒 | 66.78% |

记录时间为 CPU 环境中三轮模型训练的总时长。首次下载数据、加载环境与生成图表会额外耗时，实际运行速度随电脑性能而变化。

## 一 · 本机现场演示（已配置环境）

本节对应已经配置好 PyTorch CPU 虚拟环境、缓存了三个数据集的本机环境。若已具备这一环境，可直接按顺序演示全部三个实验。

### 第 1 步　打开终端

- Windows 开始菜单，搜索并打开 **PowerShell**。
- 或在 VS Code 中点击 **终端 → 新建终端**，使用 PowerShell 终端。

### 第 2 步　进入本地工作区并验证环境

复制下面的命令到终端，按回车。

```powershell
cd "C:\Users\ASUS\Documents\ChatGPT\计算机实践"
```

确认现有 Python 虚拟环境能够导入三个依赖库。

```powershell
.\tmp\mnist-env\Scripts\python.exe -c "import torch, torchvision, matplotlib; print(torch.__version__, torchvision.__version__, matplotlib.__version__)"
```

预期输出的版本号如下。

```text
2.9.1+cpu 0.24.1+cpu 3.10.8
```

### 第 3 步　运行 MNIST 手写数字识别

MNIST 实验识别 0 至 9 的灰度手写数字。执行下方命令，程序会从已缓存的数据加载训练与测试样本，打印 CNN 模型结构，并完成三轮训练。

```powershell
.\tmp\mnist-env\Scripts\python.exe .\mnist-cnn-from-scratch\mnist_cnn.py --dataset mnist --data-dir .\tmp\mnist-run\data --output-dir .\tmp\mnist-run\demo-figures\mnist
```

等待训练结束，终端应显示类似下面的记录。

```text
Epoch 1/3 | Mean training loss: 0.224010
Epoch 2/3 | Mean training loss: 0.055848
Epoch 3/3 | Mean training loss: 0.039680
Test accuracy: 98.77% (9,877/10,000 correct)
```

### 第 4 步　运行 Fashion-MNIST 服饰识别

保持同一虚拟环境，将数据集切换为 Fashion-MNIST。模型的单通道输入和网络参数量与 MNIST 相同，标签对应十类不同的服饰。

```powershell
.\tmp\mnist-env\Scripts\python.exe .\mnist-cnn-from-scratch\mnist_cnn.py --dataset fashion-mnist --data-dir .\tmp\mnist-run\data --output-dir .\tmp\mnist-run\demo-figures\fashion-mnist
```

记录的实测输出如下。

```text
Epoch 1/3 | Mean training loss: 0.533384
Epoch 2/3 | Mean training loss: 0.324392
Epoch 3/3 | Mean training loss: 0.279820
Test accuracy: 89.52% (8,952/10,000 correct)
```

终端还会显示每个服饰类别的召回率与混淆矩阵。完整的分类误差分析与图表见 [Fashion-MNIST 实验报告](fashion-mnist.md)。

### 第 5 步　运行 CIFAR-10 彩色物体识别

CIFAR-10 的输入为 32 × 32 的 RGB 图像，程序会自动将首个卷积层调整为三通道输入，并将展平层的特征维度调整为 2,048。

```powershell
.\tmp\mnist-env\Scripts\python.exe .\mnist-cnn-from-scratch\mnist_cnn.py --dataset cifar10 --data-dir .\tmp\mnist-run\data --output-dir .\tmp\mnist-run\demo-figures\cifar10
```

在记录的 CPU 环境中，三轮训练约需两分多钟。实测输出如下。

```text
Epoch 1/3 | Mean training loss: 1.482340
Epoch 2/3 | Mean training loss: 1.057713
Epoch 3/3 | Mean training loss: 0.886382
Test accuracy: 66.78% (6,678/10,000 correct)
```

完整的分类误差分析见 [CIFAR-10 实验报告](cifar10.md)。

### 第 6 步　打开三个实验的结果文件夹

三组命令将本次运行产生的图片分别保存到独立目录。完成运行后，打开总输出文件夹。

```powershell
explorer ".\tmp\mnist-run\demo-figures"
```

进入 `mnist`、`fashion-mnist` 或 `cifar10` 子目录查看对应图片。

## 二 · 从新的 Windows 电脑复现

如果使用新电脑或新的 Python 环境，可执行下面的初始化步骤。三个实验使用同一套依赖库。

### 第 1 步　克隆项目

在电脑上准备 Git 与 Python 3.12，打开 PowerShell 并执行。

```powershell
git clone https://github.com/ThreshoLdnnis/mnist-cnn-from-scratch.git
cd mnist-cnn-from-scratch
py -3.12 -m venv .venv
```

### 第 2 步　安装并验证 PyTorch CPU 环境

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install matplotlib==3.10.8
.\.venv\Scripts\python.exe -c "import torch, torchvision, matplotlib; print(torch.__version__, torchvision.__version__, matplotlib.__version__)"
```

使用虚拟环境内的 Python 执行上述每条命令，使依赖安装和模型运行处于同一个环境中。

### 第 3 步　按顺序运行三个实验

将以下三条命令逐条复制到终端。每条命令结束后，再开始下一个实验。

```powershell
.\.venv\Scripts\python.exe mnist_cnn.py --dataset mnist --data-dir .\data --output-dir .\figures\mnist
.\.venv\Scripts\python.exe mnist_cnn.py --dataset fashion-mnist --data-dir .\data --output-dir .\figures\fashion-mnist
.\.venv\Scripts\python.exe mnist_cnn.py --dataset cifar10 --data-dir .\data --output-dir .\figures\cifar10
```

首次运行会由 torchvision 下载并校验所选数据集，缓存至 `data/`。后续运行自动复用已有的数据文件。

查看全部可视化结果的命令如下。

```powershell
explorer ".\figures"
```

## 三 · 理解训练输出和实验图片

三个实验的训练过程使用相同的数据加载、卷积网络前向传播、交叉熵损失、SGD 参数更新及独立测试集评估方法。

| 输出文件或字段 | 查看方法与含义 |
| --- | --- |
| `training_samples.png` | 观察 9 张随机训练图像及真实类别，检查输入数据 |
| `training_loss.png` | 观察三轮平均交叉熵的变化，了解训练过程 |
| `confusion_matrix.png` | Fashion-MNIST 和 CIFAR-10 输出此图，行表示真实类别，列表示预测类别 |
| `Trainable parameters` | 终端打印的网络可训练参数总量 |
| `Mean training loss` | 所有训练样本在该轮的加权平均损失 |
| `Test accuracy` | 完整测试集上的正确分类比例及正确样本数 |
| `Per-class test recall` | 扩展实验的各个类别中分类正确的比例 |

如需重绘项目主页的三组实验对照图，可以在新电脑安装环境后的仓库目录中运行下方命令。该脚本读取仓库 `assets/` 中已经记录的三组实际运行日志。

```powershell
.\.venv\Scripts\python.exe plot_comparison.py
```

<img src="../assets/dataset_comparison.png" width="800" alt="MNIST、Fashion-MNIST 和 CIFAR-10 训练损失与最终测试准确率的实测对照">

[返回项目主页](../README.md) · [Fashion-MNIST 详细报告](fashion-mnist.md) · [CIFAR-10 详细报告](cifar10.md)
