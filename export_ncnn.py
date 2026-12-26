"""Export the configured reference and weights to a single-image NCNN graph."""
import hashlib
import logging
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock
import torch

from models.logic.basic_layer import LayerNorm
from models.logic.ncnn_backend import MODEL_DIR, NcnnModel


logger = logging.getLogger(__name__)
OUTPUTS = ("model.ncnn.param", "model.ncnn.bin")


def fingerprint(files):
    digest = hashlib.sha256()
    for path in files:
        with Path(path).open("rb") as stream:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
            digest.update(checksum.digest())
    return digest.hexdigest().encode("ascii")


def load_or_build(inputs, build_graph, *, force=False, directory=MODEL_DIR):
    """Serialize exports and publish only a model that passed validation."""
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "model.sha256"
    outputs = [directory / name for name in OUTPUTS]
    root = Path(__file__).resolve().parent
    sources = [root / "export_ncnn.py", root / "pixelization.py",
               *sorted((root / "models" / "logic").glob("*.py"))]
    with FileLock(str(directory / "export.lock")):
        key = fingerprint([*inputs, *sources])
        if not force and marker.is_file() and all(path.is_file() for path in outputs):
            if marker.read_bytes() == key + fingerprint(outputs):
                logger.info("Reusing verified NCNN model")
                return NcnnModel(directory)

        logger.info("Building NCNN model for the configured reference and weights")
        with TemporaryDirectory(dir=directory) as tmp:
            staging = Path(tmp)
            network = export(build_graph(), staging)
            generated = [staging / name for name in OUTPUTS]
            stamp = staging / marker.name
            stamp.write_bytes(key + fingerprint(generated))
            for path in [*generated, stamp]:
                path.replace(directory / path.name)
            logger.info("Verified NCNN model saved to %s", directory)
            return network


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
def export(graph, directory):
    import pnnx

    torch.manual_seed(0)
    sample = torch.rand(1, 3, 92, 68) * 2 - 1
    expected = graph(sample)
    for module in graph.modules():
        if isinstance(getattr(module, "norm", None), LayerNorm):
            module.norm = ExportNorm(module.norm)

    traced = torch.jit.trace(graph, torch.zeros(1, 3, 64, 64), check_trace=False)
    traced.save(str(directory / "model.pt"))
    subprocess.run(
        [pnnx.EXEC_PATH, "model.pt", "inputshape=[1,3,64,64]",
         "inputshape2=[1,3,80,96]", "fp16=0"],
        cwd=directory, env=dict(os.environ, OMP_NUM_THREADS="1"), check=True,
    )
    network = NcnnModel(directory)
    actual = network(sample)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-3)
    return network


if __name__ == "__main__":
    from pixelization import PixelizationModel

    PixelizationModel(backend="ncnn").load(force_export=True)
