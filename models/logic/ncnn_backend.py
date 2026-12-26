"""One-thread FP32 inference with NCNN's native x86 runtime dispatch."""
from pathlib import Path

import torch

MODEL_DIR = Path("build/ncnn")


class NcnnModel:
    def __init__(self, directory=MODEL_DIR):
        import ncnn

        if not ncnn.cpu_support_x86_avx2():
            raise RuntimeError("The NCNN backend requires an AVX2 CPU. Use INFERENCE_BACKEND: torch.")
        for name in ("model.ncnn.param", "model.ncnn.bin"):
            if not (directory / name).is_file():
                raise FileNotFoundError(f"Missing {directory / name}. Run python export_ncnn.py first.")
        self.net = ncnn.Net()
        self.net.opt.num_threads = 1
        self.net.opt.use_fp16_storage = False
        self.net.opt.use_fp16_packed = False
        if (self.net.load_param(str(directory / "model.ncnn.param")) or
                self.net.load_model(str(directory / "model.ncnn.bin"))):
            raise RuntimeError("Cannot load NCNN model. Run python export_ncnn.py first.")

    def __call__(self, image):
        import ncnn

        with self.net.create_extractor() as extractor:
            if extractor.input("in0", ncnn.Mat(image.contiguous().numpy(), batch_index=0).clone()):
                raise RuntimeError("NCNN input failed")
            status, result = extractor.extract("out0")
            if status:
                raise RuntimeError(f"NCNN inference failed ({status})")
            return torch.from_numpy(result.numpy(batch_index=0).copy())
