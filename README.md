# ReliGaze

**Reliability-aware in-vehicle gaze estimation with occlusion-conditioned sparse mixture of experts**

Chinese | [English](#english)

`ReliGaze` is the official implementation of the final model in our paper. It estimates an explicit occlusion prior from a frozen high-resolution branch and uses it in three places: as an **occlusion-conditioned router** in a sparse Mixture-of-Experts (OC-MoE), as an **extra input to the gaze head**, and as a **bounded soft weight** on the training loss. A frozen CLIP branch supplies semantic prototypes and patch tokens to compensate for occluded regions.

<p align="center">
  <img src="fig_architecture.png" alt="ReliGaze architecture" width="85%">
</p>

This repository contains **only the final method (OCER-R2)** reported in the paper — a learnable level-to-expert assignment matrix together with a mutual-information regularizer. Ablation variants, diagnostic scripts and figure-generation code are intentionally excluded.

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10-blue.svg" alt="python">
  <img src="https://img.shields.io/badge/pytorch-%3E%3D2.0-orange.svg" alt="pytorch">
  <img src="https://img.shields.io/badge/license-MIT-green.svg" alt="license">
</p>

## Key results

| Method | IVGaze MAE (°) | AP<4° | AP<6° | AP<8° |
|---|---|---|---|---|
| **ReliGaze (ours)** | **6.15 ± 0.55** | 39.5 | 57.6 | 73.3 |

Three-fold subject-wise cross-validation on IVGaze. See the paper for full comparisons.

## Method

The model has four modules:

1. **Multi-scale grid tokens** — trainable ResNet-18; a 7×7 spatial grid is kept at each of four stages (196 tokens) with SE recalibration and auxiliary heads.
2. **CLIP semantic + patch branch** — frozen CLIP ViT-B/16; five text-prototype groups give 2 semantic tokens and the patch features give 49 tokens.
3. **High-resolution branch + occlusion prior** — frozen truncated ResNet-18 gives 49 tokens and predicts the prior `c` ( supervision `L_occ`, `C_max = 1.0`).
4. **OC-MoE regression head** — 6-layer Transformer; the first 2 layers use dense FFN and the last 4 use OC-MoE (Top-2 of 8 routed experts + 1 shared expert). The OCER gate computes

   `s = W_g x + α · w(c)ᵀ A`,

   where `w(c)` are five RBF level weights and `A ∈ R^{5×8}` is a learnable, block-initialized assignment matrix. A mutual-information loss and a load-balancing loss are added to the total objective.

Training is two-stage: for the first 3 epochs the occlusion condition is disabled (pure visual routing, full loss weights), then `c` is injected into the gate and bounded soft weighting `w = max(1 − c, 0.2)` is activated.

## Repository structure

```
ReliGaze/
├── models/
│   ├── reli_gaze.py      # final model (OCER-R2): all modules, gate, losses
│   ├── resnet.py         # ResNet-18 backbone used by the multi-scale branch
│   └── __init__.py
├── data/
│   ├── reader_occ.py     # IVGaze Origin/Norm data reader (original protocol)
│   └── __init__.py
├── configs/
│   └── train.yaml        # training / data configuration
├── train.py              # two-stage training entry point (3-fold)
├── evaluate.py           # MAE + AP@k evaluation
├── requirements.txt
├── fig_architecture.png  # overview figure from the paper
├── LICENSE
└── README.md
```

## Installation

```bash
git clone https://github.com/WUBBYYDS/ReliGaze.git
cd ReliGaze
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git   # OpenAI CLIP
```

Tested with Python 3.10 and PyTorch 2.6 / CUDA 12.4.

## Data preparation

Download [IVGaze](https://github.com/yihuacheng/IVGaze). The reader follows the dataset's **normalized-view protocol** and loads paired Origin/Norm annotations:

```
data/IVGaze/
├── Origin/  (normalized-view protocol uses Norm/ images as model input)
├── Norm/<image files>
│   └── label_class/train0_occ.txt, train1_occ.txt, train2_occ.txt
└── Origin/label_class/train0_occ.txt, ...
```

Each annotation file is whitespace-separated with a header. The **Norm** line layout is:

```
<face_path>  <gaze_3d(comma-sep)>  <head_3d>  <zone>  <origin>  ...  <svec(comma-sep)>  ...  <occlusion>
```

`data/reader_occ.py` parses these fields, converts the 3D gaze vector to `(yaw, pitch)` with `gazeto2d`, and returns `norm_face`, `occlusion` and `normGaze` in the exact batch format the model expects. The occlusion level is one of `{0.0, 0.6, 0.7, 0.8, 0.9}` (paper's session-name rule). The three `train{0,1,2}_occ.txt` files define the subject-wise folds.

Set `data.images`, `data.origin_folds` and `data.norm_folds` in `configs/train.yaml` to your local paths; keep fold *k* consistent between the Origin and Norm lists.

## Training

```bash
# Train fold 0 (repeat with --fold 1 / --fold 2 for three-fold CV)
python train.py --config configs/train.yaml --fold 0
```

Checkpoints are written to `checkpoints/reli_gaze_fold{k}.pt`.

## Evaluation

```bash
python evaluate.py --checkpoint checkpoints/reli_gaze_fold0.pt \
                   --config configs/train.yaml --fold 0
```

This prints the mean 3D angular error and AP<2°/4°/6°/8°, matching Table 1 of the paper.

## Citation

If this code helps your research, please cite our paper:

```bibtex
@article{wu2026reli_gaze,
  title   = {Reliability-aware In-vehicle Gaze Estimation with Occlusion-Conditioned Sparse Mixture of Experts},
  author  = {Wu, Bingbing and Wang, Hui and Dang, Ruochen and Hu, Bingliang and Wang, Quan},
  journal = {Submitted},
  year    = {2026}
}
```

(Please update the citation with the final venue and DOI upon acceptance.)

## License

Released under the [MIT License](LICENSE).

---

<a name="english"></a>
## English

This repository is the official final implementation of **ReliGaze**. For the full description of the method, data protocol and experimental results, please refer to the Chinese section above and the accompanying paper. Only the final OCER-R2 model is included; ablation variants and visualization scripts are omitted.
