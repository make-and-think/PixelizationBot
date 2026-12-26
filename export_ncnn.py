"""Export the configured reference and weights to a single-image NCNN graph."""
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pnnx
import torch

from models.logic.basic_layer import LayerNorm
from models.logic.ncnn_backend import MODEL_DIR, NcnnModel
from pixelization import PixelizationModel


class ExportNorm(torch.nn.Module):
    """Express sample standard deviation using operations supported by NCNN."""

    def __init__(self, norm):
        super().__init__()
        self.gamma = norm.gamma
        self.beta = norm.beta
        self.eps = norm.eps

    def forward(self, x):
        axes = (1, 2, 3)
        centered = x - x.mean(axes, keepdim=True)
        # Keep the spatial element count dynamic when tracing rectangular images.
        ones = x[:, :1] * 0.0 + 1.0
        count = ones.sum(axes, keepdim=True) * self.gamma.numel()
        variance = (centered * centered).sum(axes, keepdim=True) / (count - 1.0)
        normalized = centered / (variance.sqrt() + self.eps)
        return normalized * self.gamma.view(1, -1, 1, 1) + self.beta.view(1, -1, 1, 1)


@torch.no_grad()
def export():
    model = PixelizationModel(backend="torch")
    model.load()
    graph = model.network.cpu()
    torch.manual_seed(0)
    sample = torch.rand(1, 3, 92, 68) * 2 - 1
    expected = graph(sample)
    for module in graph.modules():
        if isinstance(getattr(module, "norm", None), LayerNorm):
            module.norm = ExportNorm(module.norm)

    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        traced = torch.jit.trace(graph, torch.zeros(1, 3, 64, 64), check_trace=False)
        traced.save(str(directory / "model.pt"))
        subprocess.run(
            [pnnx.EXEC_PATH, "model.pt", "inputshape=[1,3,64,64]",
             "inputshape2=[1,3,80,96]", "fp16=0"],
            cwd=directory, env=dict(os.environ, OMP_NUM_THREADS="1"), check=True,
        )
        actual = NcnnModel(directory)(sample)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-3)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        for filename in ("model.ncnn.param", "model.ncnn.bin"):
            shutil.copyfile(directory / filename, MODEL_DIR / filename)
        print(f"Verified NCNN model saved to {MODEL_DIR}")


if __name__ == "__main__":
    export()
