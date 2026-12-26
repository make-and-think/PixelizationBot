# PixelizationBot

PixelizationBot is a Telegram bot that allows you to pixelate images. It uses machine learning models to process images and provides a convenient interface for interaction via Telegram.
![alt text](repository-open-graph-furry.png)
## Demo:
[@pixelizationaibot](https://t.me/pixelizationaibot)

## Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com/yourusername/PixelizationBot.git
   cd PixelizationBot
   ```

2. **Install the required dependencies:**

   Use Python 3.11 or newer. The CPU and CUDA environments share
   `requirements_common.txt`. The steps below use Python 3.11 on Linux.

   ```bash
   python3.11 -m venv venv
   source venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   python -m pip check
   ```

   For an NVIDIA GPU with a CUDA 12.6 compatible driver, use
   `requirements_cuda.txt` in place of `requirements.txt` and set
   `FORCE_USE_CPU: false`. PyTorch selects its required CUDA runtime libraries.

3. **Download the models:**
   
   The bot downloads two checkpoints (186 MB total) from [Hugging Face](https://huggingface.co/ashleykleynhans/pixelization/tree/main) on first use.
   The generator already contains the VGG19 feature weights. Existing installations can leave
   `pixelart_vgg19.pth` and `VGG19_PATH` in place. The bot ignores both.

   For manual installation, place these files in `models/`:

   | URL | Filename |
   |-----|----------|
   | [Alias network](https://drive.google.com/file/d/17f2rKnZOpnO9ATwRXgqLz5u5AZsyDvq_/view?usp=sharing) | alias_net.pth |
   | [Generator](https://drive.google.com/file/d/1i_8xL3stbLWNF4kdQJ50ZhnRFhSDh3Az/view?usp=sharing) | 160_net_G_A.pth |

   Alternative download link for models: 
   - [Pixeldrain](https://pixeldrain.com/u/QfmACJAG)
   - [HuggingFace 🤗](https://huggingface.co/ashleykleynhans/pixelization/tree/main)
   

## Configuration Setup

1. **Create a configuration file:**

Copy `config/config.yml.example` to `config/config.yml` and edit it according to your needs.
 

`cp config/config.yml.example config/config.yml`   


2. **Configuration parameters:**
   - **Bot config:**
     - `API_ID` and `API_HASH`: Your Telegram application identifiers.
     - `API_TOKEN`: Your bot's token.
   - **Model config:**
     - `NETG_PATH` and `ALIASNET_PATH` specify the checkpoint paths.
     - `REFERENCE_PATH`: path where stored coloro scheme image reference
   - **Worker config:**
     - `FORCE_USE_CPU`: Force to use CPU (if you have cuda card in your computer)
     - `NUM_PROCESS`: Number of workers for image processing.
     - `NUM_TORCH_THREADS`: How many CPU cores will be used.
     - `MODEL_KEEP_ALIVE_SECONDS`: Time in seconds for which models remain loaded during inactivity.
   - **Queue config:**
     - `SLOTS_QUANTITY`: How many one user can send pictures in queue.
     - `DELAY_STATUS`: How long before we need to update the queue message in seconds

   Also you can use flag `--config` when start script, and set custom path for your configuration
   ```bash
   python3 main.py # looking in work folder by path config/config.yml
   
   python3 main.py --config /home/foxgirl/config/config.yml # take config by custom path
   ```

## Single-thread CPU inference

The default `torch` backend computes the eight style-dependent convolution
kernels once when the model loads. Both backends sample the final convolution
at stride four, using the same centers as the previous nearest-neighbor resize.

### Optional NCNN backend for x86 AVX2

Install the optional dependencies once with
`python -m pip install -r requirements_ncnn.txt`. Set the following values
in the bot configuration and start the bot normally.

```yaml
INFERENCE_BACKEND: ncnn
FORCE_USE_CPU: true
NUM_PROCESS: 1
NUM_TORCH_THREADS: 1
```

Before connecting to Telegram, the bot builds the NCNN model and validates
its FP32 output against PyTorch. It stores the verified files in `build/ncnn/`.
Later starts reuse those files unless the reference, weights or model code
change, or the cached files are missing or damaged. Keep both PyTorch
checkpoints available for these checks. Missing checkpoints download automatically.

A failed validation stops startup and leaves the previous export in place.
To force a rebuild, run `python export_ncnn.py --config config/config.yml`.

NCNN checks AVX2 support at startup and selects CPU kernels at runtime.
Each queue worker runs one single-threaded extractor. Keep one worker for a
single-core budget. PyTorch is still used for image preprocessing. FP32
rounding can cause small differences in PNG colors. Set `INFERENCE_BACKEND`
back to `torch` to use the original checkpoints directly.

Run `python -m unittest discover -s tests -v` to check the optimized graph.
The NCNN comparison uses the default reference and checkpoints and runs
when the exported model is present.

## Example systemd Service

```systemd
[Unit]
Description=Pixelization ML model Telegram bot.

[Service]
Restart=on-abort
Type=simple
ExecStart=PixelizationBot/venv/bin/python3 main.py # Set path to 
WorkingDirectory=PixelizationBot #Path where installed PixelizationBot

[Install]
WantedBy=default.target
```

# Credits
- [txlyre](https://github.com/txlyre) - prototype demo
- [Th3ro](https://github.com/Th3roo)  - memory leak fix and support with another developing
- [Taruu](https://github.com/Taruu)   - Idea author and developing 

## Original repo project:
 - https://github.com/WuZongWei6/Pixelization


# TODO 
 - Make better queue system (always can be better)
 - Remade Model network from scrap
 - make custom lib for better conversation