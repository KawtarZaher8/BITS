# Self-Supervised Learning as Discrete Communication (BITS)

Official code for **"Self-Supervised Learning as Discrete Communication"**.
<br>
Authors: Kawtar Zaher\*, Ilyass Moummad\*, Olivier Buisson, Alexis Joly (\*equal contribution).

[![arXiv](https://img.shields.io/badge/arXiv-2602.09764-b31b1b.svg)](https://arxiv.org/abs/2602.09764)
[![ICML 2026](https://img.shields.io/badge/ICML-2026-blue.svg)](https://icml.cc/virtual/2026/poster/60607)

<p align="center"><img src="assets/schema.png" width="85%" alt="BITS overview"></p>

## TL;DR

Most self-supervised learning (SSL) methods align *continuous* features across views, which gives little control over how information is spread across dimensions. We instead cast SSL as **discrete communication between a teacher and a student**: the teacher sends a multi-label **binary message** through a fixed-capacity channel (e.g. 256 bits), and the student has to predict it from a different view of the same image. The backbone still learns continuous representations; the binary task is only the pretext objective. We call the method **BITS** (**B**inary **I**nformation **T**ransmission for **S**elf-**S**upervision).

**Key ingredients**

- **Binary channel:** a projection head outputs `B` logits, and a sigmoid turns each into a per-bit Bernoulli probability.
- **Teacher targets:** the teacher's probabilities are hard-thresholded at 0.5 into a binary code (no gradient on the teacher side; the teacher is an EMA of the student).
- **Loss:** symmetric cross-view per-bit binary cross-entropy, plus a coding-rate regularizer on the L2-normalized pre-sigmoid logits (weight `beta`).
- **Head reinitialization (BITS-reset):** the projection head is periodically re-sampled (every `n` epochs) so embeddings stay predictive across many different discrete encodings. The backbone is never reset.

## Results

ViT-B/16, pretrained on ImageNet-1K for 100 epochs. Numbers are from the paper.

| Method | k-NN | Linear probe | Retrieval (mAP) |
|---|---|---|---|
| DINO | 72.39 | 76.3 | 35.68 |
| SimDINO | 69.52 | 75.3 | 38.62 |
| **BITS-fixed** | **73.32** | **76.7** | **43.44** |
| **BITS-reset** | **73.5** | **77.8** | **50.64** |

<figure align="center">
  <img src="assets/human_nohuman.png" width="85%" alt="Bit 0">
  <figcaption>Example of samples from two ImageNet classes, conditioned on bit 0. The bit encodes the presence of a human interacting with the class object.</figcaption>
</figure>


## Installation

```bash
conda create -n bits python=3.10 -y
conda activate bits
pip install -r requirements.txt
```

- `cd bitsv1` first, as it is the code for **BITS**. All commands below are run from there.
- `bitsv2` is still WIP.

## Data

- **Pretraining:** ImageNet-1K. Create a `dataroot/` folder inside `bitsv1/` and place your datasets there, e.g. `bitsv1/dataroot/ImageNet/train` and `bitsv1/dataroot/ImageNet/val`, see `--data_path` in `scripts/run.sh`.
- **Evaluation datasets** (download separately):
  - Retrieval: ImageNetV2, ImageNet100, PASCAL VOC 2012, COCO 2014
  - Dense tasks: COCO 2017 (MaskCut), DAVIS 2017
  - Severe domain shift: Birds525, Food101, iNat2019, PlantNet300k

## Pretraining

Check scripts. Details coming soon ...

## Evaluation

Check scripts. Details Coming soon ...

## Pretrained checkpoints

| Model | Head reset | Epochs | Download |
|---|---|---|---|
| ViT-B/16 BITS-reset | yes | 100 | coming soon ... |
| ViT-B/16 BITS-fixed | no | 100 | coming soon ... |

## Citation

```bibtex
@inproceedings{zaher2026bits,
  title     = {Self-Supervised Learning as Discrete Communication},
  author    = {Zaher, Kawtar and Moummad, Ilyass and Buisson, Olivier and Joly, Alexis},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2026},
  note      = {arXiv:2602.09764}
}
```

## Acknowledgements

This codebase builds on [SimDINO](https://github.com/RobinWu218/SimDINO) and [DINO](https://github.com/facebookresearch/dino).