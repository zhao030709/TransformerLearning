# 快速开始指南 🚀

欢迎来到 Transformer 学习之旅!这份指南将帮助你快速上手。

## 第一步:检查环境

确保你已经安装了 Python 3.8+:

```powershell
python --version
```

## 第二步:安装依赖

```powershell
# 在项目根目录下
pip install -r requirements.txt
```

这将安装:
- PyTorch (深度学习框架)
- NumPy (数值计算)
- Matplotlib (可视化)
- Seaborn (统计图表)

## 第三步:从哪里开始?

### 🎯 推荐学习路径

#### 1. 先阅读学习路线图 (5分钟)
```
📖 docs/00_学习路线图.md
```
了解完整的学习计划和资源

#### 2. 学习自注意力机制 (第1天)

**理论** (2小时):
```
📖 docs/01_自注意力机制原理.md
```

**实践** (2小时):
```powershell
cd code
python 01_self_attention.py
```

你会看到:
- ✅ 详细的计算步骤
- ✅ 注意力权重可视化
- ✅ 实际运行示例

#### 3. 学习多头注意力 (第2天)

**理论**:
```
📖 docs/02_多头注意力机制.md
```

**实践**:
```powershell
python 02_multi_head_attention.py
```

#### 4. 学习完整 Transformer (第3-4天)

**理论**:
```
📖 docs/03_Transformer架构详解.md
```

**实践**:
```powershell
python 03_transformer_model.py
```

#### 5. 实战项目 (第5-7天)

```powershell
cd ../projects/simple_addition
python train.py
```

训练一个简单的加法模型!

---

## 📂 项目结构一览

```
TransformerLearning/
│
├── README.md                      ← 主学习指南
├── QUICK_START.md                 ← 你在这里!
├── requirements.txt               ← 依赖包列表
│
├── docs/                          ← 📖 理论文档
│   ├── 00_学习路线图.md
│   ├── 01_自注意力机制原理.md
│   ├── 02_多头注意力机制.md
│   └── 03_Transformer架构详解.md
│
├── code/                          ← 💻 代码实现
│   ├── 01_self_attention.py
│   ├── 02_multi_head_attention.py
│   └── 03_transformer_model.py
│
└── projects/                      ← 🎯 实战项目
    └── simple_addition/
        ├── README.md
        └── train.py
```

---

## ⚡ 快速测试

想立即看到效果? 运行这个:

```powershell
cd code
python 01_self_attention.py
```

你会看到:
1. 详细的计算过程
2. 注意力权重矩阵
3. 可视化图表

**预计时间**: 10-30秒

---

## 💡 学习建议

### ✅ 推荐做法
- 按顺序学习 (01 → 02 → 03)
- 边读文档边运行代码
- 修改参数做实验
- 记录学习笔记

### ❌ 避免
- 跳过理论直接看代码
- 只看不练
- 遇到问题就放弃

---

## 🆘 遇到问题?

### 常见问题

#### Q1: 导入 torch 报错
```
ImportError: No module named 'torch'
```

**解决**:
```powershell
pip install torch
```

#### Q2: 代码运行很慢
**解决**: 这是正常的,CPU 模式下会慢一些。如果有 GPU:
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

#### Q3: 可视化图表不显示
**解决**: 确保安装了 matplotlib:
```powershell
pip install matplotlib seaborn
```

---

## 📊 学习进度追踪

在学习过程中,勾选你完成的内容:

### 第一周
- [ ] 阅读学习路线图
- [ ] 理解自注意力机制
- [ ] 运行自注意力代码
- [ ] 理解多头注意力
- [ ] 运行多头注意力代码
- [ ] 理解完整 Transformer 架构
- [ ] 运行 Transformer 代码

### 第二周
- [ ] 完成加法项目训练
- [ ] 达到 >90% 准确率
- [ ] 尝试调整超参数
- [ ] 可视化训练过程

---

## 🎓 完成学习后

你将能够:
- ✅ 解释 Transformer 的工作原理
- ✅ 从零实现完整的 Transformer
- ✅ 训练自己的序列模型
- ✅ 理解 BERT、GPT 等模型

---

## 🚀 开始吧!

准备好了吗? 让我们开始第一步:

```powershell
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行第一个示例
cd code
python 01_self_attention.py
```

**祝你学习愉快!** 🎉

---

## 📞 更多资源

- 原始论文: [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- PyTorch 教程: [pytorch.org/tutorials](https://pytorch.org/tutorials/)
- Hugging Face: [huggingface.co](https://huggingface.co/)

有任何问题,欢迎探索文档和代码注释! 💪
