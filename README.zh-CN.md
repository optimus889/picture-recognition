[English](README.md) | **中文**

# 通用图像识别与比对框架（人脸 / 通用图像）

基于 PyTorch 的图像识别 Notebook：迁移学习训练特征提取模型，支持分类、1:1 比对、1:N 检索和开放集识别。人脸和通用图像都能用。

## 功能

| 能力 | 说明 |
|---|---|
| 图像分类 / 身份识别 | 在 `ImageFolder` 格式数据上训练，可选 softmax 或 ArcFace 分类头 |
| 特征提取 | 输出 L2 归一化特征向量，直接用余弦相似度比较 |
| 1:1 比对 | 判断两张图是否为同一人 / 同一类 |
| 1:N 检索与识别 | 建立图库，Top-K 相似检索；低于阈值返回 `unknown` |
| 阈值标定 | 在验证集上自动寻找最佳相似度阈值 |
| 可替换骨干网络 | facenet (InceptionResnetV1)、resnet18/34/50、efficientnet_b0、mobilenet_v3_large、convnext_tiny、vit_b_16 |
| 零训练模式 | 不训练，直接用预训练特征做以图搜图 |

## 结果

[Kaggle Face Recognition Dataset](https://www.kaggle.com/datasets/vasukipatel/face-recognition-dataset)（31 人，约 2500 张 MTCNN 裁剪人脸），骨干 `facenet` + ArcFace 头，在 502 张留出验证图片上：

| 指标 | 结果 |
|---|---|
| 分类准确率 Top-1 | 99.80% |
| 1:1 比对平衡准确率 | 99.19%（阈值 0.393） |
| 1:N 检索准确率 Top-1 | 99.80% |

## 快速开始

```bash
pip install -r requirements.txt
jupyter notebook picture_recognition.ipynb
```

> 如果 `facenet-pytorch` 对 torch 的版本要求与已装版本冲突，可以用 `pip install facenet-pytorch --no-deps` 安装。

## 数据准备

数据集**不包含在仓库中**，来源：[Kaggle - Face Recognition Dataset](https://www.kaggle.com/datasets/vasukipatel/face-recognition-dataset)。请从 Kaggle 下载，遵守其使用许可。

下载后按以下结构放置图片，每个子文件夹是一个类别（一个人）：

```
data/faces_mtcnn/
├── person_A/  001.jpg  002.jpg ...
├── person_B/  001.jpg ...
└── ...
```

然后在 Notebook 第 8 节修改 `Config(data_dir=...)`。原始图片未裁剪人脸时，可设置 `use_face_detector=True`，用 MTCNN 自动裁剪。

如果数据目录不存在，Notebook 会自动生成一个合成演示数据集，用来跑通整个流程。

## 模型权重

训练得到的 `checkpoints/best_model.pt`（约 108MB）和图库 `checkpoints/gallery.npz` 不在仓库中，运行 Notebook 第 8–10 节会重新生成。

## 目录结构

```
.
├── picture_recognition.ipynb   # 主 Notebook
├── requirements.txt
├── README.md                   # 英文说明
├── README.zh-CN.md             # 中文说明
├── data/                       # 数据集（自行准备，已忽略）
└── checkpoints/                # 模型与图库（训练生成，已忽略）
```
