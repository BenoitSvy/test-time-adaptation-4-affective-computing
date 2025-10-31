# Test-Time Affective Computing Personalization, for subject-based pain recognition

## MSc research internship at ETS-CNRS Montreal, March-July 2025

This project implements a pain recognition system using a ResNet18 backbone
with test time adaptation methods. The model is trained on the Biovid dataset
and can adapt to new subjects during inference using various adaptation methods.

## Setup

1. Create a conda environment:
```bash
conda create -n ttavenv python=3.8
conda activate ttavenv
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download Dataset:
```bash
chmod +x biovid/copy_biovid.sh
./biovid/copy_biovid.sh
```

Modify paths if necessary in `/biovid/copy_biovid.sh` :
```sh
SRC_BASE="/export/datasets/public/Biovid/sub_red_classes_img" #path where the dataset is stored (classified by subjects)
SOURCE_BASE="/projets/Bsavary/sub_red_classes_img/source" #path where you want to copy all 77 source subjects
TARGET_BASE="/projets/Bsavary/sub_red_classes_img/target" #path where you want to copy all 10 target subjects

```

Reminder of the Biovid Dataset structure:
- Source data: 77 subjects for training
- Target data: 10 subjects for test time adaptation
- Each subject folder contains multiple video folders
- Video folders are named with either 'BL1' (no pain) or 'PA4' (pain)

## Protocol

### 1. Training on Source Data

Train the model on source data:
```bash
python source/train.py
```

This will:
- Train a ResNet18 model with a 2-class classification head
- Use 70% of frames for training, 30% for validation
- Save the best model to `source/best_model.pth`
- Generate training metrics plots in `source/plots/`

### 2. Test Time Adaptation

Run test time adaptation on target data:

To run a specific method:
```bash
python target/tta.py target/cfgs/<method>.yaml
```

To run all methods once:
```bash
chmod +x target/run_tta.sh
./target/run_tta.sh
```

This will run adaptation methods:
1. Source-only (baseline)
2. Batch Normalization adaptation
3. TENT (Test-Time Entropy Minimization)
4. ViTTA (Video Test-Time Adaptation)

For each method, it will:
- Process each subject and video sequentially
- Adapt the model on frames batches
- Compute metrics (accuracy, F1 scores, entropy, confusion matrix)
- Generate UMAP visualizations of feature space
- Save results in `target/results/<method>/`

## Configuration

### Source Training Configuration (`source/cfg.yaml`)

You can manually change `source_base` path in this file:
```yaml
source_dir: "/projets/Bsavary/sub_red_classes_img/source"
```

### TTA Configurations (`target/cfgs/*.yaml`)

You can manually change `target_base` path in these files:
```yaml
target_base: "/projets/Bsavary/sub_red_classes_img/target"
```

#### Source Only (`source_only.yaml`)
#### BatchNorm (`batch_norm.yaml`)
#### TENT (`tent.yaml`)
#### ViTTA (`vitta.yaml`)

## Output Structure

```
target/results/
├── source_only/
│   └──run_<date>_<hour>
│      ├── metrics.json
│      ├── metrics_averages.json
│      ├── tta.log
│      └── plots/
│          └── <subject>/
│              └── <video>/
│                  └── batch_*.png
├── batch_norm/
│   └── ...
├── tent/
│   └── ...
└── vitta/
    └── ...
```

## GPU Requirements

The code is optimized for GPU usage. Make sure you have:
- CUDA-compatible GPU
- CUDA toolkit installed
- PyTorch with CUDA support

The code will automatically use GPU if available, falling back to CPU if not.

## Logging

The code includes comprehensive logging:
- Training progress and metrics
- Adaptation progress per subject and video
- Batch-wise metrics and visualizations
- Memory usage and GPU utilization