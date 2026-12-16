# Rethinking Semantic Segmentation Strategies for Earth Observation Foundation Models

Official code for the IEEE TGRS paper *"Rethinking Semantic Segmentation Strategies for Earth Observation Foundation Models"* by Filip Wolf, Blaž Rolih and Luka Čehovin Zajc.

<div align="center">
  <image src="splash_image.png" width="600px" />
  <p></p>
</div>

Authors: [Filip Wolf](https://www.vicos.si/people/filip_wolf), [Blaž Rolih](https://www.vicos.si/people/blaz_rolih/), [Luka Čehovin Zajc.](https://www.vicos.si/people/luka_cehovin_zajc/)

[[`Paper`](https://arxiv.org/abs/2612.24482)]

## Installation

```bash
pip install -r requirements.txt
```

The backbone is loaded with `torch.hub` from the [DINOv3 repository](https://github.com/facebookresearch/dinov3). To use a local clone of the DINOv3 repository instead of GitHub, add `--hub_repo /path/to/dinov3 --hub_source local`.

## Usage

```python
import torch
from fmrefineseg import FMRefineSeg

model = FMRefineSeg(num_classes=2, in_chans=13, weights="dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
model.load_trainable("outputs/sen1floods11/best.pth")  # DM + RM weights
model = model.cuda().eval()

with torch.no_grad():
    logits = model(image.cuda())  
    pred = logits.argmax(1)      
```

### Training and evaluation

```bash
# train
python train.py --config configs/spacenet.yaml --data_root /path/to/data \
    --fm_weights /path/to/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth --output_dir outputs/spacenet

# eval
python train.py --config configs/spacenet.yaml --data_root /path/to/data \
    --fm_weights ... --eval --checkpoint outputs/spacenet/best.pth
```

## Citation

```bibtex
@article{wolf2026rethinking,
  title   = {Rethinking Semantic Segmentation Strategies for Earth Observation Foundation Models},
  author  = {Wolf, Filip and Rolih, Bla{\v{z}} and {\v{C}}ehovin Zajc, Luka},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026}
}
```

## Acknowledgements

The training utilities are adapted from [MAE](https://github.com/facebookresearch/mae). The backbone is [DINOv3](https://github.com/facebookresearch/dinov3).
