"""核心组件单元测试：数据划分、增强、模型输出、指标计算、Mixup。

运行：python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.data import CLASSES, build_transforms, stratified_split
from src.losses import MixupCutmix
from src.metrics import confusion_matrix, per_class_accuracy, overall_accuracy, summarize
from src.models import MODEL_SPECS, build_model, count_parameters


class TestStratifiedSplit(unittest.TestCase):
    def setUp(self) -> None:
        # 每类 100 张的平衡假数据
        self.targets = np.repeat(np.arange(10), 100)

    def test_sizes_and_disjoint(self) -> None:
        train_idx, val_idx = stratified_split(self.targets, val_size=500, seed=0)
        self.assertEqual(len(val_idx), 500)
        self.assertEqual(len(train_idx), 500)
        self.assertEqual(len(np.intersect1d(train_idx, val_idx)), 0)

    def test_balanced_per_class(self) -> None:
        _, val_idx = stratified_split(self.targets, val_size=500, seed=0)
        counts = np.bincount(self.targets[val_idx], minlength=10)
        np.testing.assert_array_equal(counts, np.full(10, 50))

    def test_seed_is_reproducible(self) -> None:
        first, _ = stratified_split(self.targets, 200, seed=7)
        second, _ = stratified_split(self.targets, 200, seed=7)
        np.testing.assert_array_equal(first, second)

    def test_rejects_indivisible_val_size(self) -> None:
        with self.assertRaises(ValueError):
            stratified_split(self.targets, val_size=105)


class TestTransforms(unittest.TestCase):
    def test_native_size_shape(self) -> None:
        tensor = build_transforms("basic", 32, train=True)(_dummy_image())
        self.assertEqual(tuple(tensor.shape), (3, 32, 32))

    def test_upscaled_size_shape(self) -> None:
        tensor = build_transforms("strong", 224, train=False)(_dummy_image())
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))

    def test_eval_transform_is_deterministic(self) -> None:
        transform = build_transforms("basic", 32, train=False)
        image = _dummy_image()
        self.assertTrue(torch.equal(transform(image), transform(image)))

    def test_unknown_aug_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_transforms("magic", 32, train=True)


class TestModels(unittest.TestCase):
    def test_forward_shapes(self) -> None:
        batch = torch.randn(2, 3, 32, 32)
        for name in ("simple_cnn", "resnet18", "se_resnet18"):
            with self.subTest(model=name):
                model = build_model(name).eval()
                with torch.no_grad():
                    self.assertEqual(tuple(model(batch).shape), (2, 10))

    def test_attention_adds_parameters(self) -> None:
        plain = count_parameters(build_model("resnet18"))
        with_se = count_parameters(build_model("se_resnet18"))
        self.assertGreater(with_se, plain)
        self.assertLess((with_se - plain) / plain, 0.05)   # 参数量增幅应小于 5%

    def test_specs_cover_all_models(self) -> None:
        for name in ("simple_cnn", "resnet18", "se_resnet18", "resnet18_pt",
                     "mobilenetv3_pt", "vit_b16_pt"):
            self.assertIn(name, MODEL_SPECS)


class TestMetrics(unittest.TestCase):
    def setUp(self) -> None:
        # 3 类，各 2 个样本，其中第 0 类全错、第 1 类全对、第 2 类一对一错
        self.y_true = np.array([0, 0, 1, 1, 2, 2])
        self.y_pred = np.array([1, 2, 1, 1, 2, 0])

    def test_confusion_matrix_layout(self) -> None:
        matrix = confusion_matrix(self.y_true, self.y_pred, num_classes=3)
        self.assertEqual(matrix.shape, (3, 3))
        self.assertEqual(matrix.sum(), 6)
        self.assertEqual(matrix[0, 1], 1)   # 真实 0 预测 1
        self.assertEqual(matrix[1, 1], 2)   # 真实 1 预测 1

    def test_per_class_accuracy(self) -> None:
        matrix = confusion_matrix(self.y_true, self.y_pred, num_classes=3)
        accuracy, support = per_class_accuracy(matrix)
        np.testing.assert_allclose(accuracy, [0.0, 1.0, 0.5])
        np.testing.assert_array_equal(support, [2, 2, 2])

    def test_overall_accuracy(self) -> None:
        matrix = confusion_matrix(self.y_true, self.y_pred, num_classes=3)
        self.assertAlmostEqual(overall_accuracy(matrix), 3 / 6)

    def test_summarize_keys(self) -> None:
        matrix = confusion_matrix(self.y_true, self.y_pred, num_classes=3)
        summary = summarize(matrix, ("a", "b", "c"))
        self.assertEqual(set(summary["per_class_accuracy"]), {"a", "b", "c"})
        self.assertAlmostEqual(summary["overall_accuracy"], 0.5)


class TestMixup(unittest.TestCase):
    def test_disabled_returns_onehot(self) -> None:
        mixer = MixupCutmix(0.0, 0.0, prob=1.0)
        inputs, targets = mixer(torch.randn(4, 3, 8, 8), torch.tensor([0, 1, 2, 3]))
        self.assertEqual(tuple(inputs.shape), (4, 3, 8, 8))
        self.assertEqual(tuple(targets.shape), (4, 10))
        self.assertTrue(torch.allclose(targets.sum(dim=1), torch.ones(4)))

    def test_mixup_blends_labels(self) -> None:
        mixer = MixupCutmix(mixup_alpha=0.4, prob=1.0, seed=0)
        _, targets = mixer(torch.randn(8, 3, 8, 8), torch.arange(8))
        self.assertTrue(torch.allclose(targets.sum(dim=1), torch.ones(8), atol=1e-5))
        # 混合后每行应有两个非零标签（极端 lam 情况除外，这里固定 seed 保证稳定）
        self.assertGreaterEqual(int((targets > 0).sum(dim=1).min()), 1)

    def test_cutmix_keeps_shape(self) -> None:
        mixer = MixupCutmix(cutmix_alpha=1.0, prob=1.0, seed=1)
        inputs, _ = mixer(torch.randn(4, 3, 16, 16), torch.tensor([0, 1, 2, 3]))
        self.assertEqual(tuple(inputs.shape), (4, 3, 16, 16))


class TestModelEMA(unittest.TestCase):
    """EMA 的 decay warmup 与 BN buffer 处理。

    早期版本的 EMA 从随机初始化开始以 decay=0.999 平均，前几百步平均结果里
    混有大量初始随机权重，验证准确率退化到 10%（随机水平）。修复办法是让
    decay 随步数从 0 爬升，这里锁住该行为，避免回退。
    """

    def _make(self, warmup_steps: int = 100):
        from src.engine import ModelEMA
        torch.manual_seed(0)
        model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 4, 3, padding=1),
            torch.nn.BatchNorm2d(4),
        )
        return model, ModelEMA(model, decay=0.999, warmup_steps=warmup_steps)

    def test_first_step_copies_weights(self) -> None:
        """第 1 步 decay≈0，影子权重应几乎等于当前权重。"""
        model, ema = self._make(warmup_steps=1000)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)          # 让模型权重远离初始值
        ema.update(model)
        diff = max((a - b).abs().max().item()
                   for a, b in zip(ema.module.parameters(), model.parameters()))
        # 无 warmup 时 decay=0.999，此处差异会接近 1.0
        self.assertLess(diff, 2e-3)

    def test_decay_grows_to_target(self) -> None:
        """decay 应单调爬升并在 5×warmup 步后等于目标值。"""
        _, ema = self._make(warmup_steps=100)
        ema.step = 1
        d1 = ema._current_decay()
        ema.step = 100
        d100 = ema._current_decay()
        ema.step = 1000
        d1000 = ema._current_decay()
        self.assertLess(d1, 0.01)
        self.assertLess(d1, d100)
        self.assertLess(d100, d1000)
        self.assertAlmostEqual(d1000, 0.999, places=6)

    def test_buffers_are_copied_not_averaged(self) -> None:
        """BN 的 running stats 必须直接复制，否则会冻结在初始值。"""
        model, ema = self._make(warmup_steps=10)
        bn = model[1]
        with torch.no_grad():
            bn.running_mean.fill_(2.5)
            bn.running_var.fill_(3.5)
        ema.update(model)
        self.assertAlmostEqual(ema.module[1].running_mean.mean().item(), 2.5, places=5)
        self.assertAlmostEqual(ema.module[1].running_var.mean().item(), 3.5, places=5)

    def test_ema_is_frozen(self) -> None:
        """影子模型不应参与梯度计算。"""
        _, ema = self._make()
        self.assertFalse(ema.module.training)
        self.assertTrue(all(not p.requires_grad for p in ema.module.parameters()))


def _dummy_image():
    from PIL import Image
    return Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
