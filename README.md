# UDMT

**Uncertainty-Driven Mean Teacher for Semi-Supervised Condition-Constrained Salient Object Detection**

UDMT learns to segment salient objects in rain, fog, low light, and other challenging conditions using a small fraction of labeled images. A single forward pass produces a saliency map and a pixel-wise uncertainty map.

This repository contains the PyTorch implementation of the default UDMT model, including training, segmentation evaluation, and prediction. Datasets and model weights are distributed separately.

## How UDMT works

The [network](model/sod_net.py) uses a PVTv2-B2 encoder and an FPN decoder. Two heads predict the mean foreground probability and the concentration of a Beta distribution. The evidence head receives detached decoder features.

| Component | Role in training |
| --- | --- |
| [Beta negative log-likelihood](losses.py) | Trains the evidence head using the teacher's foreground probability on a weakly augmented image and the student's prediction on a strongly augmented view. |
| [Uniform pixel weighting](losses.py) | Gives each pixel equal weight when the student learns from hard pseudo-labels. The evidence loss remains active. |
| [Harmonic evidence-weighted EMA](train.py) | Aggregates teacher evidence across pixels and adjusts the teacher update according to the current batch's reliability relative to recent batches. |

The student learns from ground-truth masks using binary cross-entropy and soft IoU. Evidence learning and teacher updates start at the first iteration. After 15 warm-up epochs, the pseudo-label consistency weight increases over 20 epochs.

## Results reported in the paper

The following results use **10% labeled training images**. Lower MAE and higher mean F, mean E, and S-measure indicate better segmentation.

| Test set | MAE ↓ | Mean F ↑ | Mean E ↑ | S-measure ↑ |
| --- | ---: | ---: | ---: | ---: |
| WXSOD-sys | 0.0182 | 0.8905 | 0.9568 | 0.9176 |
| WXSOD-real | 0.0160 | 0.8807 | 0.9552 | 0.9231 |
| CSOD10K | 0.0422 | 0.8142 | 0.8949 | 0.8579 |

## Installation

Use Python 3.9 or later. Training uses CUDA with automatic mixed precision when available and otherwise runs on CPU.

```bash
git clone https://github.com/TurnHug/UDMT-main.git UDMT
cd UDMT
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Encoder initialization

Training expects an ImageNet-pretrained PVTv2-B2 encoder at `~/.cache/UDMT/backbone.pth`. To obtain compatible weights through timm, run the following once in your environment. This requires internet access.

```python
from pathlib import Path
import timm
import torch

path = Path.home() / ".cache" / "UDMT" / "backbone.pth"
path.parent.mkdir(parents=True, exist_ok=True)
encoder = timm.create_model("pvt_v2_b2", pretrained=True, features_only=True)
torch.save(encoder.state_dict(), path)
```

Alternatively, pass `--weights /path/to/backbone.pth` to training. Use `--from_scratch` for a quick pipeline check without pretraining. Evaluation and prediction only require a trained UDMT teacher checkpoint.

## Dataset layout

Each split contains two directories. Pair images and binary masks by filename stem, for example `images/001.jpg` and `masks/001.png`.

```text
WXSOD_data/
  train_sys/{input,gt}/
  test_sys/{input,gt}/
  test_real/{input,gt}/

CSOD10K/
  train/{images,masks}/
  test/{images,masks}/
```

The [data loader](data/sod_dataset.py) also accepts split directories such as `train-Image/` and `train-Mask/`. It builds the training pool from paired filenames before selecting the labeled subset. Only the labeled subset's masks are read during training. Images without matching mask filenames are excluded from the pool.

## Train and evaluate

Replace the dataset paths below with your local paths. Choose a separate output directory for each run because training overwrites the latest teacher checkpoint after every epoch.

### WXSOD

```bash
python train.py --data_root /path/to/WXSOD_data --output runs/WXSOD
python eval.py --data_root /path/to/WXSOD_data \
  --checkpoint runs/WXSOD/teacher_latest.pth --output runs/WXSOD
```

### CSOD10K

```bash
python train.py --data_root /path/to/CSOD10K --train_split train --output runs/CSOD10K
python eval.py --data_root /path/to/CSOD10K --test_splits test \
  --checkpoint runs/CSOD10K/teacher_latest.pth --output runs/CSOD10K
```

[Default settings](config.py) use 352 × 352 inputs, seed 42, 8 labeled and 8 unlabeled images per step, and a forgetting factor of 0.999. AdamW runs for 60 epochs with cosine learning rate decay from 1e-4 to 1e-6. Set `--labeled_ratio 0.05` or `--labeled_ratio 0.20` to change the annotation budget.

Training saves `config.json`, `split.json`, and `teacher_latest.pth`. Evaluation resizes predictions to the ground-truth mask resolution and writes the four segmentation metrics to `eval_results.json`.

## Predict saliency and uncertainty

```bash
python test.py --checkpoint runs/WXSOD/teacher_latest.pth \
  --input /path/to/images --output predictions
```

The input can be a single image or a directory. Both outputs are grayscale PNGs at the original image resolution, scaled from 0 to 255.

- `predictions/saliency/` — brighter pixels have higher foreground probability.
- `predictions/uncertainty/` — brighter pixels have lower evidence and higher epistemic uncertainty.

## License

[MIT](LICENSE)
