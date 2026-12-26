"""Run from the repository root with python -m unittest discover -s tests."""
import unittest
from pathlib import Path

import torch

from models.logic.inference import fixed_model
from models.logic.networks import define_G
from models.logic.ncnn_backend import MODEL_DIR, NcnnModel


class InferenceTests(unittest.TestCase):
    @torch.no_grad()
    def test_fixed_style_and_sampling(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        generator = define_G(3, 3, 64, "c2pGen", "instance")
        alias = define_G(3, 3, 64, "antialias", "instance")
        reference = torch.randn(1, 3, 64, 64)
        images = [torch.randn(1, 3, 52, 80), torch.randn(1, 3, 96, 60)]
        expected = [alias(generator(image, reference))[:, :, 2::4, 2::4] for image in images]
        network = fixed_model(generator, alias, reference)
        for image, output in zip(images, expected):
            torch.testing.assert_close(network(image), output, atol=1e-5, rtol=0)

    @unittest.skipUnless((MODEL_DIR / "model.ncnn.bin").exists(), "Run export_ncnn.py first")
    def test_exported_network(self):
        # The bot's config parser reads sys.argv at import time. Use the same
        # default checkpoints and reference directly without Telegram credentials.
        from PIL import Image
        from torchvision.transforms.functional import to_tensor

        torch.set_num_threads(1)
        net = NcnnModel()
        generator = define_G(3, 3, 64, "c2pGen", "instance")
        alias = define_G(3, 3, 64, "antialias", "instance")
        for model, name in [(generator, "160_net_G_A.pth"), (alias, "alias_net.pth")]:
            model.load_state_dict(torch.load(Path("models") / name, map_location="cpu", weights_only=True),
                                  strict=False)
        with Image.open("images/reference.png") as image:
            reference = to_tensor(image.convert("L").convert("RGB")).unsqueeze(0) * 2 - 1
        with torch.no_grad():
            for height, width in [(64, 64), (72, 104)]:
                x = torch.rand(1, 3, height, width) * 2 - 1
                expected = alias(generator(x, reference))[:, :, 2::4, 2::4]
                torch.testing.assert_close(net(x), expected, atol=1e-3, rtol=0)
