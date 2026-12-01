"""CIFAR-10 图像分类实验包。

模块划分：
    data.py       数据加载、分层划分、数据增强
    models/       模型定义与注册表
    engine.py     训练/验证循环、早停、学习率调度
    losses.py     标签平滑与 Mixup/CutMix 损失
    metrics.py    混淆矩阵、每类准确率
    plots.py      训练曲线、混淆矩阵、对比图、误分类样本
    gradcam.py    Grad-CAM 可解释性
"""

__version__ = "1.0.0"
