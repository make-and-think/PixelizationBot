import gc
import sys
import os
import logging
from PIL import Image
import numpy as np
import torch
import torchvision.transforms as transforms
import colorsys
from huggingface_hub import hf_hub_download


from models.logic.networks import define_G
from models.logic.inference import fixed_model
from config.config import config

NETG_PATH = config.NETG_PATH
ALIASNET_PATH = config.ALIASNET_PATH
REFERENCE_PATH = config.REFERENCE_PATH

if config.__dict__.get("NUM_PROCESS"):
    torch.set_num_threads(1)

# TODO MOVE to config file
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/pixelization.log", mode='w')
    ]
)
logger = logging.getLogger(__name__)


# def save(tensor, file: BinaryIO, pixel_size=4, upscale_after=True, original_img=None, copy_hue=False, copy_sat=False):
#     img = to_image(tensor, pixel_size, upscale_after, original_img, copy_hue, copy_sat)
#     img.save(file)
#     logger.info(f"Image saved to {file}")

def download_model_if_not_exists(model_name_key, model_path):
    repo_id = config.get("HUGGINGFACE_REPO")
    model_name = config.get(model_name_key)
    
    if not repo_id or not model_name:
        raise ValueError("HUGGINGFACE_REPO or model name is not set in the configuration file.")
    
    if not os.path.exists(model_path):
        logger.info(f"Downloading {model_name} from Hugging Face Hub ({repo_id})...")
        hf_hub_download(repo_id=repo_id, filename=model_name, local_dir=os.path.dirname(model_path))
        logger.info(f"Model {model_name} downloaded successfully.")
        
class PixelizationModel:
    def __init__(self, netG_path=NETG_PATH, aliasnet_path=ALIASNET_PATH, reference_path=REFERENCE_PATH,
                 backend=None):
        self.backend = backend or config.get("INFERENCE_BACKEND") or "torch"
        if self.backend not in ("torch", "ncnn"):
            raise ValueError(f"Unknown inference backend: {self.backend}")
        self.device = torch.device("cuda" if self.backend == "torch" and torch.cuda.is_available() else "cpu")

        logger.info(f"Using device: {self.device}")

        self.netG_path = netG_path
        self.aliasnet_path = aliasnet_path
        self.reference_path = reference_path
        self.network = None

    @staticmethod
    def process(input_img: Image, pixel_size=4) -> torch.Tensor:
        input_img = input_img.resize((input_img.width * 4 // pixel_size, input_img.height * 4 // pixel_size))

        ow, oh = input_img.size
        nw = int(round(ow / 4) * 4)
        nh = int(round(oh / 4) * 4)

        left = (ow - nw) // 2
        top = (oh - nh) // 2
        right = left + nw
        bottom = top + nh

        input_img = input_img.crop((left, top, right, bottom))

        transformer = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

        return transformer(input_img)[None, :, :, :]

    @staticmethod
    def rgb_to_hsv_array(rgb):
        r, g, b = rgb[..., 0] / 255.0, rgb[..., 1] / 255.0, rgb[..., 2] / 255.0
        hsv = np.array([colorsys.rgb_to_hsv(r[i], g[i], b[i]) for i in range(len(r))])
        return hsv

    @staticmethod
    def load_model_weights(model, weights_path, device):
        logger.info(f"Loading model weights from: {weights_path}")
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)
        missing, _ = model.load_state_dict(state_dict, strict=False)
        missing_vgg = [key for key in missing if key.startswith("PBEnc.vgg.")]
        if missing_vgg:
            raise RuntimeError(f"{weights_path} is missing VGG19 features: {missing_vgg}")
        return model

    def color_image(self, img: Image.Image, original_img: Image.Image, copy_hue, copy_sat):
        """copy original hue and saturation"""
        img = img.convert("RGB")
        original_img = original_img.convert("RGB")

        img_data = np.array(img)
        original_data = np.array(original_img)

        original_hsv = self.rgb_to_hsv_array(original_data.reshape(-1, 3))
        img_hsv = self.rgb_to_hsv_array(img_data.reshape(-1, 3))

        if copy_hue:
            img_hsv[:, 0] = original_hsv[:, 0]
        if copy_sat:
            img_hsv[:, 1] = original_hsv[:, 1]

        rgb = np.array([colorsys.hsv_to_rgb(h, s, v) for h, s, v in img_hsv])
        img_data = (rgb * 255).astype(np.uint8).reshape(img_data.shape)

        return Image.fromarray(img_data)

    def to_image(self, tensor, pixel_size, upscale_after, original_img, copy_hue, copy_sat):
        img = tensor.squeeze().cpu().numpy()
        img = ((img + 1) / 2 * 255).astype(np.uint8)
        img = np.transpose(img, (1, 2, 0))
        img = Image.fromarray(img)

        if copy_hue or copy_sat:
            original_img = original_img.resize(img.size, resample=Image.Resampling.NEAREST)
            img = self.color_image(img, original_img, copy_hue, copy_sat)

        if upscale_after:
            img = img.resize((img.width * pixel_size, img.height * pixel_size), resample=Image.Resampling.NEAREST)

        return img

    def unload(self):
        logger.info("Unload models...")
        self.network = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def load(self, *, force_export=False):
        logger.info("Loading %s model...", self.backend)
        download_model_if_not_exists("NETG_MODEL_NAME", self.netG_path)
        download_model_if_not_exists("ALIASNET_MODEL_NAME", self.aliasnet_path)

        if self.backend == "ncnn":
            from export_ncnn import load_or_build
            inputs = (self.netG_path, self.aliasnet_path, self.reference_path)
            self.network = load_or_build(inputs, self._torch_network, force=force_export)
        else:
            self.network = self._torch_network()
        logger.info("Models loaded successfully")

    def _torch_network(self):
        gpu_ids = [0] if self.device.type == "cuda" else []
        generator = define_G(3, 3, 64, "c2pGen", "instance", gpu_ids=gpu_ids)
        alias = define_G(3, 3, 64, "antialias", "instance", gpu_ids=gpu_ids)
        self.load_model_weights(generator, self.netG_path, self.device)
        self.load_model_weights(alias, self.aliasnet_path, self.device)

        with Image.open(self.reference_path) as image:
            reference = self.process(image.convert("L").convert("RGB")).to(self.device)
        return fixed_model(generator, alias, reference)

    def pixelize(self, input_img: Image.Image, pixel_size=4, upscale_after=True, copy_hue=False,
                 copy_sat=False) -> Image.Image:
        logger.info(f"Pixelizing image with pixel size {pixel_size}")

        with torch.inference_mode():
            original_img = input_img.convert('RGB')
            in_t = self.process(original_img, pixel_size).to(self.device)
            out_t = self.network(in_t)

        return self.to_image(out_t, pixel_size, upscale_after, original_img, copy_hue, copy_sat)





def main():
    if len(sys.argv) < 4:
        logger.error(
            "Usage: python pixelization.py <input_image> <output_image> <pixel_size> [--upscale-after] [--copy-hue] [--copy-sat]")
        sys.exit(1)

    input_image = sys.argv[1]
    output_image = sys.argv[2]
    pixel_size = int(sys.argv[3])

    upscale_after = '--upscale-after' in sys.argv
    copy_hue = '--copy-hue' in sys.argv
    copy_sat = '--copy-sat' in sys.argv

    if not os.path.isfile(input_image):
        logger.error(f"Input image '{input_image}' does not exist.")
        sys.exit(1)

    model = PixelizationModel()
    model.load()

    # Загружаем изображение и обрабатываем его
    original_img = Image.open(input_image)
    processed_img = model.pixelize(original_img, pixel_size, upscale_after, copy_hue, copy_sat)

    processed_img.save(output_image)
    logger.info(f"Image saved to {output_image}")


if __name__ == "__main__":
    main()
