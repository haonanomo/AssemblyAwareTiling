<h1 align="center">Assembly-aware Tiling for Standing Polyominoes</h1>

<p align="center">
  <a href="https://haonanomo.github.io/AssemblyAwareTiling/"><img src="https://img.shields.io/badge/Project-Page-2878B5" alt="Project Page"></a>
  <a href="https://haonanomo.github.io/AssemblyAwareTiling/assets/paper.pdf"><img src="https://img.shields.io/badge/Paper-PDF-B54136" alt="Paper PDF"></a>
  <a href="https://doi.org/10.1145/3829340.3842268"><img src="https://img.shields.io/badge/ACM-DOI-0085CA" alt="ACM DOI"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Citation-BibTeX-5C6975" alt="Citation BibTeX"></a>
</p>

<p align="center">
  <a href="https://orcid.org/0009-0003-6086-3932">Haonan Zhang</a>,
  <a href="https://orcid.org/0009-0002-3295-5795">Wenjun Liu</a>,
  <a href="https://orcid.org/0009-0005-8630-5765">Xingxin He</a>,
  <a href="https://stevenhan1991.github.io/">Jun Han</a>,
  <a href="https://kiki007.github.io/">Ziqi Wang</a>
</p>

<p align="center">The Hong Kong University of Science and Technology</p>

<p align="center">
  <img src="docs/assets/institutions.svg" alt="HKUST, ISD, Von Neumann Institute and Robotics Institute" width="720">
</p>

<p align="center"><strong>SIGGRAPH Asia 2026</strong></p>

<p align="center">
  <a href="https://haonanomo.github.io/AssemblyAwareTiling/"><img src="docs/assets/teaser.png" alt="Standing polyomino structures and dual-arm robotic assembly" width="100%"></a>
</p>

## Installation

- **Platform:** Linux or Windows with WSL2 for GPU acceleration. On native Windows, JAX supports CPU only.
- **Python:** >=3.11.

```bash
pip install -e .
```

## Data Terms

- **Tiled boards:** Cell-level piece IDs representing full or partial tilings.
- **Piece states:** Piece-level status: 0 = removed, 1 = placed, 2 = held.
- **Hold masks:** Cell-level binary masks: 1 = held pieces or virtual support; 0 = all other cells.

## Tiling Policy

### Training

- **Input:** PNG masks, a JAX tiling stability checker, and an optional sequence policy.
- **Output:** Tiling policy checkpoints, tiled boards, and stability training data.

```bash
python train_til.py
```

### Inference

- **Input:** PNG masks, a tiling policy, a JAX tiling stability checker, and an optional sequence policy.
- **Output:** Tiled boards.

```bash
python infer_til.py
```

## Sequence Policy

IK tables contain grasp candidates and collision data. Generate them separately from tiled boards before training or inference:

```bash
python -m tiling_rl.sequence.ik_batched precompute_dir --board_dir <board_dir>
```

### Training

- **Input:** Tiled boards, IK tables, and a JAX sequence stability checker.
- **Output:** Sequence policy checkpoints and stability training data.

```bash
python train_seq.py --board_dir <board_dir>
```

### Inference

- **Input:** Tiled boards, IK tables, a sequence policy, and a JAX sequence stability checker.
- **Output:** Tiled boards and piece states.

```bash
python infer_seq.py --board_dir <board_dir>
```

## Stability Checker

Checker training uses PyTorch; MCTS in both tiling and sequence uses JAX. Convert PyTorch checkpoints to JAX with `convert_checker_til.py` or `convert_checker_seq.py` in the stability module. Note that untiled regions are treated as connected rigid pieces for tiling and as virtual support for sequence.

### Training

- **Input:** Tiled boards, stability labels, and optional hold masks in NPZ files.
- **Output:** PyTorch stability checker checkpoints.

```bash
python train_stability.py --task tiling --data_dir <data_dir>
python train_stability.py --task seq --data_dir <data_dir>
```

### Inference

- **Input:** Tiled boards, a JAX stability checker, and optional hold masks.
- **Output:** Stability predictions.

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{zhang2026assembly,
  title     = {Assembly-aware Tiling for Standing Polyominoes},
  author    = {Zhang, Haonan and Liu, Wenjun and He, Xingxin and
               Han, Jun and Wang, Ziqi},
  booktitle = {Proceedings of the SIGGRAPH Asia 2026 Conference Papers},
  series    = {SA Conference Papers '26},
  year      = {2026},
  pages     = {1--11},
  publisher = {ACM},
  doi       = {10.1145/3829340.3842268},
  url       = {https://doi.org/10.1145/3829340.3842268}
}
```
