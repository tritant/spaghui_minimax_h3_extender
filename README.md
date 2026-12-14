# MiniMax H3 Extender for SpaghUI

Native SpaghUI port of [ComfyUI MiniMax H3 Extender](https://github.com/tritant/ComfyUI_MiniMax_H3_Extender): generate long, continuous MiniMax H3 videos from multiple clips while keeping motion, picture and sound continuous between them.

## Features

- Clip-by-clip or full-batch generation, with per-clip prompt, duration, seed and LoRA
- Motion Context: each clip continues from the end of the previous one (pictures and audio)
- Ref2VA references (images, videos, audio) and FL2VA first/last frames
- Automatic resolution from the references
- Refine (latent upscaler), Auto Tone and Face Refine in Final Decode
- Projects: save, load and continue an existing video

## Nodes

- **MiniMax H3 Extender**
- **MiniMax H3 Extender Final Decode / Preview**
- **MiniMax H3 Prompt Pack Bridge**
- **MiniMax H3 Reference Pack Bridge**
- **MiniMax H3 Tail From Latent**

## Usage

Connect SpaghUI's MiniMax H3 loaders to the Extender: the diffusion model (Ref2VA and/or FL2VA), the Qwen3-VL text encoder, the H3 video VAE and the H3 audio VAE. Connect the Extender's cache to Final Decode / Preview, then run.

Final videos are saved to `data/outputs/MiniMax_H3_Extender` unless you set an output directory.

## Requirements

- SpaghUI 0.1.6 (H3 timeline guides and samplers, RelayVSR)
- RelayVSR x2 in Final Decode downloads its model and Flash VAE from Comfy-Org/RelayVSR on first use, to `models/diffusion_models` and `models/vae`
- Face Refine uses `ultralytics` and `scenedetect` (installed by the Manager from `requirements.txt`). The pack asks for `ultralytics-opencv-headless` and `scenedetect` 0.6, which use the `opencv-python-headless` that SpaghUI ships; `ultralytics` and `scenedetect` 0.7 would install `opencv-python` over it

## Not included

- Face Refine samplers other than Euler (all schedulers are available)

## License

Apache-2.0. See [THIRD_PARTY_NOTICE.md](THIRD_PARTY_NOTICE.md) for credits.
