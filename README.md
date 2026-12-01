# SAMRoad++: Road Segmentation Using Segment Anything Models

**Deep Learning Project — Group 19**  
**Plaksha University**

## Overview

This repository contains the implementation and experiments for our Deep Learning project on road extraction from satellite imagery using **SAMRoad++**.

The project focuses on predicting road masks from satellite images. It explores the use of Segment Anything Model (SAM)-based visual representations and topology-aware learning for road segmentation.

## Repository Structure

```text
Deep-learning-Project/
├── configs/                  # Model and training configurations
├── src/                      # Core model, dataset, and training code
├── scripts/
│   ├── preprocessing/         # Dataset-specific preprocessing
│   └── utilities/             # Supporting utilities
├── third_party/
│   └── sam/                  # Segment Anything implementation
├── datasets/                 # Local datasets (not tracked by Git)
├── checkpoints/              # Local pretrained weights (not tracked)
├── experiments/              # Experiment-related files
├── docs/                     # Project documentation and visualizations
├── examples/                 # Example masks and predictions
├── outputs/                  # Generated outputs
├── tests/                    # Tests
├── .gitignore
└── README.md
```

## Datasets

The repository includes preprocessing support for:

- **DeepGlobe Road Extraction Dataset** — primary dataset used for road segmentation experiments.
- **SpaceNet** — additional dataset preprocessing support.
- **CityScale** — additional dataset preprocessing support.

Datasets are not included in this repository. Download the required datasets separately and place them in the corresponding directories under `datasets/`.

## Model Checkpoints

Pretrained weights are not included in this repository.

Place the required checkpoints in the following locations:

```text
checkpoints/
├── mae/
│   └── mae_pretrain_vit_base.pth
└── sam/
    └── sam_vit_b_01ec64.pth
```

## Installation

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd Deep-learning-Project
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

> A `requirements.txt` file will be added once the project dependencies have been finalized.

## Configuration

Training and model configurations are stored in the `configs/` directory.

Available configurations include:

- `samroadplus_deepglobe.yaml`
- `toponet_vitb_256_deepglobe.yaml`

## Training

The main training implementation is located in:

```text
src/train.py
```

Use the appropriate configuration file when launching training. Refer to the configuration and script arguments for the required parameters.

## Evaluation

The evaluation implementation is located in:

```text
src/test.py
```

It supports evaluation using a specified model checkpoint.

## Examples and Visualizations

Sample road masks, overlays, and skeleton visualizations are available in `examples/`.

Additional project visualizations and documentation are available in `docs/`.

## Acknowledgements

This project builds upon the Segment Anything Model (SAM). The upstream implementation is retained under `third_party/sam/`, along with its original license and attribution.

## Authors

**Group 19**  
Deep Learning Project  
Plaksha University
