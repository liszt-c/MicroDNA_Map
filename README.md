# MicroDNA Map

[English](README.md) | [中文](README-zh.md)

MicroDNA Map is a computational screening framework for identifying and prioritizing candidate microDNA loci directly from non-enriched whole-genome sequencing (WGS) data, while also supporting pre-enriched circular DNA libraries and assembled sequences. The workflow integrates three modules: (1) **MicroScan** (`micro_coverage`), a micro-scale read-depth pre-scanner that isolates focal coverage gains (150–5,000 bp) against a 20 kb local rolling baseline; (2) **ResNet-ConvSA** (`ResNetSelfAttention`), a 1D residual convolutional classifier with convolutional self-attention; and (3) a **cascaded sliding-window discriminator** that smooths per-window probabilities to localize discrete candidate intervals.


---

## Repository Structure

```text
MicroDNA_Map/
├── config.py                       # Global paths, hyperparameters, CV splits, and MicroScan defaults
├── requirements.txt                # Core Python dependencies
├── data/
│   ├── raw/                        # Input coordinate tables (.xlsx) and paired-end FASTQ files
│   └── processed/                  # Standardized FASTA datasets (eccDNA.fa, otherDNA.fa)
├── refs/                           # Reference genome FASTA and indices (.fai, BWA, optional .cnn)
├── models/                         # Pretrained checkpoints and 5-fold CV weights (models/cv/)
├── results/                        # Predictions, metrics, and intermediate screening outputs
├── src/
│   ├── model.py                    # ResNet-ConvSA (ResNetSelfAttention) architecture
│   ├── dataloader.py               # Lazy byte-offset FASTA dataset and chromosome-grouped 5-fold CV splitter
│   ├── dataprocess.py              # Sequence normalization, FASTA header parsing, and one-hot encoding
│   ├── hnm.py                      # Online hard negative mining (HNM) resampling module
│   ├── utils.py                    # Sequence/BAM utilities, CPU thread configuration, and stage timing
│   └── pipeline/
│       ├── micro_coverage_pipeline.py  # MicroScan micro-scale read-depth pre-scanner (default)
│       └── cnvkit_pipeline.py          # Macro-scale CNVkit baseline wrapper
├── scripts/
│   ├── process_data.py             # Extract standardized sequences from coordinate spreadsheets
│   ├── sample_negatives.py         # Sample gap-free genomic background negatives
│   ├── train.py                    # Balanced chromosome-grouped 5-fold CV training with online HNM
│   ├── verify.py                   # Held-out fold and 5-fold ensemble evaluation
│   ├── compare_hnm.py              # Probability density (KDE) comparison before and after HNM
│   ├── predict.py                  # Fixed-length classification and cascaded sliding-window inference
│   ├── batch_process.py            # End-to-end paired-end FASTQ screening workflow
│   └── ablation_layer_size.py      # Base channel-width (LAYER_SIZE) ablation script
└── benchmark/
    ├── config_real.yaml            # Spike-in simulation configuration (authentic microDNA sequences)
    ├── config_random.yaml          # Spike-in negative control configuration (GC-matched random fragments)
    ├── run_benchmark.py            # 10-phase spike-in simulation and evaluation orchestrator
    ├── microdna_junction_rescuer.py# Multi-modal circular junction read rescue and Top-K stratification
    ├── perturbation_test.py        # GC-preserved shuffling and in silico saturation mutagenesis
    ├── models_comparison/          # Baseline architectures (ResNet50, ConvSA-ablated ResNet, Transformer)
    ├── simulate/                   # Circle-seq and WGS spike-in read simulators
    ├── detect/                     # Detection wrappers (MicroDNA Map, Circle-Map, direct genome scan)
    ├── evaluate/                   # Two-perspective interval overlap metrics and LOD analysis
    └── visualize/                  # Benchmark summary plotting utilities
```

---

## Installation

Clone the repository and create a Conda environment:

```bash
git clone https://github.com/liszt-c/MicroDNA_Map.git
cd MicroDNA_Map
conda create -n microdna python=3.9 -y
conda activate microdna

# Install PyTorch matching your CUDA runtime (example: CUDA 12.1)
conda install pytorch==2.2.1 torchvision==0.17.1 torchaudio==2.2.1 pytorch-cuda=12.1 -c pytorch -c nvidia

# Install Python dependencies
pip install -r requirements.txt
pip install openpyxl
```

External command-line tools required in `PATH`:

- `bwa` and `samtools` (required for WGS alignment, BAM indexing, and sequence extraction)
- `cnvkit.py` (optional; required only for the comparative `--pipeline cnvkit` baseline)
- `Circle-Map` (optional; required only for spike-in benchmark comparisons)

---

## Usage

All entry-point scripts accept `--help` for complete option listings.

### 1. End-to-End WGS Screening (`scripts/batch_process.py`)

Runs paired-end read alignment (`bwa mem`), candidate pre-screening (`micro_coverage` by default; `cnvkit` optional), sequence extraction, and cascaded sliding-window inference. Input FASTQ pairs in `--input-dir` should be uncompressed (`*_1.fastq`/`*_2.fastq`, `*_R1.fastq`/`*_R2.fastq`, or `.fq` equivalents).

Key options:

- `--input-dir`: Directory containing paired-end FASTQ files (default: `data/raw`).
- `--pipeline`: Pre-screening backend, `micro_coverage` (MicroScan, default) or `cnvkit`.
- `--model`: Single checkpoint (`.pth`) or 5-fold CV directory (`models/cv`).
- `--threads`: CPU threads for alignment and pre-screening.
- `--limit`: Discriminator probability threshold (default: `0.75`).
- `--window-size`, `--fold-change`, `--cluster-max-len`: MicroScan window span, local fold-change cutoff, and maximum cluster span (defaults: `200`, `1.15`, `5000`).
- `--cleanup` / `--keep-bam`: Remove intermediate files after completion, optionally retaining sorted BAM and `.bai` files.
- `--output-dir`: Output directory for `{sample}_microDNA.bed`, `{sample}_microDNA.fasta`, and per-sample/cohort timing summaries (`*_timing_summary.tsv`).

```bash
# Default MicroScan (micro_coverage) workflow with 5-fold ensemble inference
python scripts/batch_process.py \
    --input-dir data/raw \
    --model models/cv \
    --threads 16 \
    --cleanup --keep-bam \
    --output-dir results/predictions

# Comparative macro-scale CNVkit workflow
python scripts/batch_process.py \
    --input-dir data/raw \
    --pipeline cnvkit \
    --model models/cv \
    --threads 16
```

### 2. Sequence Inference (`scripts/predict.py`)

Scores pre-extracted 400 bp sequences (`short` mode) or localizes candidates across longer DNA segments (`long` mode) using a single checkpoint or a 5-fold soft-voting ensemble.

Key options:

- `--input`: Input FASTA file or directory of `.fa`/`.fasta` files.
- `--mode`: `short` (single-pass 400 bp scoring -> TSV) or `long` (cascaded sliding-window localization -> BED and FASTA; default: `long`).
- `--model`: Checkpoint path (`.pth`) or CV directory (defaults to `models/cv` if populated, otherwise `models/best_model.pth`).
- `--limit`: Classification probability threshold (default: `0.75`).
- `--min-region-len`: Minimum retained interval length in bp for `long` mode (default: `150`).
- `--batch-size`: Inference batch size (adaptive default: `1024` on GPU, `256` on CPU).
- `--threads`: CPU thread count (capped at physical cores when running on CPU).
- `--output-dir`: Output directory for predictions and timing summaries.

```bash
# Fixed-length (400 bp) batch scoring
python scripts/predict.py \
    --input data/test_short.fa \
    --mode short \
    --model models/cv \
    --batch-size 512

# Long-sequence cascaded sliding-window scanning (5-fold ensemble)
python scripts/predict.py \
    --input data/test_long.fa \
    --mode long \
    --model models/cv \
    --limit 0.75 \
    --output-dir results/predictions
```

### 3. Direct Reference Scanning (`benchmark/detect/run_microdna_map_direct.py`) [Not Recommended]

Scans reference genome segments directly with the classifier without read alignment or coverage pre-screening. Because omitting coverage filtering increases runtime and background false discoveries, this script is intended only for ablation studies or coverage-free reference comparisons rather than routine WGS analysis.

```bash
python benchmark/detect/run_microdna_map_direct.py \
    --reference refs/hg19.fa \
    --model_path models/best_model.pth \
    --output_dir results/direct_scan \
    --region chr21 --region chr22 \
    --limit 0.99
```

---

## Training and Evaluation

### 1. Dataset Construction (`scripts/process_data.py`, `scripts/sample_negatives.py`)

Extracts standardized 400 bp positive and negative sequences from Excel coordinate tables (`--mode expand` pads shorter loci bilaterally with reference flanks; `--mode middle` extracts central segments from spans exceeding `--min-span`) and supplements gap-free background negatives from the reference genome.

```bash
python scripts/process_data.py \
    --input data/raw/eccDNA_annotations.xlsx \
    --label ecc --mode expand --target-len 400 --ref refs/hg19.fa

python scripts/process_data.py \
    --input data/raw/otherDNA_annotations.xlsx \
    --label other --mode middle --min-span 600 --target-len 400 --ref refs/hg19.fa

python scripts/sample_negatives.py --ratio 1.2 --ref refs/hg19.fa
```

### 2. Model Training (`scripts/train.py`)

Trains ResNet-ConvSA under the balanced chromosome-grouped 5-fold cross-validation scheme defined in `config.py` (3 training folds, 1 validation fold, 1 held-out test fold) with Flooding regularization and online hard negative mining restricted to active training chromosomes.

Key options:

- `--cv` / `--fold`: Run all 5 folds (`--cv`) or a single specified fold (`1`–`5`).
- `--base-epochs`, `--hnm-rounds`, `--hnm-epochs`: Base training epochs (`30`), HNM resampling rounds (`1`), and per-round HNM epochs (`20`).
- `--layer-size`, `--batch-size`, `--lr`: Base channel width (`8`), batch size (`256`), and initial learning rate (`0.001`).
- `--balanced`: Enable class-balanced weighted random sampling.
- `--output-dir`: Output directory for checkpoints and CV summary tables (`cv_summary_metrics.csv`/`.tsv`).

```bash
# Full balanced chromosome-grouped 5-fold cross-validation
python scripts/train.py \
    --cv --base-epochs 30 --hnm-rounds 1 --hnm-epochs 20 \
    --layer-size 8 --balanced --output-dir models/cv

# Train a single fold (e.g., Fold 1)
python scripts/train.py \
    --fold 1 --base-epochs 30 --hnm-rounds 1 --hnm-epochs 20 \
    --layer-size 8 --balanced --output-dir models/fold_1
```

### 3. Model Evaluation and HNM Comparison (`scripts/verify.py`, `scripts/compare_hnm.py`)

Evaluates held-out test chromosomes or full datasets (exporting Accuracy, AUC-ROC, Precision, Recall, Specificity, F1, MCC, and ROC/PR/confusion plots) and compares pre- vs. post-HNM probability density distributions (KDE).

```bash
# Evaluate Fold 1 checkpoint on its held-out test chromosomes
python scripts/verify.py \
    --model models/cv/fold1_best_model.pth \
    --fold 1 --threshold 0.5 --output-dir results/metrics/fold1

# Evaluate 5-fold ensemble across the full dataset
python scripts/verify.py \
    --model models/cv --threshold 0.5 --output-dir results/metrics/ensemble

# Compare probability densities before and after HNM
python scripts/compare_hnm.py \
    --task all --model-base models/base.pth --model-hnm models/best_model.pth
```

---

## Benchmarking

### 1. Channel-Capacity Ablation and Baseline Comparisons

```bash
# Sweep ResNet-ConvSA base channel widths
python scripts/ablation_layer_size.py --sizes 2 4 8 16 32 64 --epochs 40 --balanced

# Train and evaluate comparative baseline architectures (resnet50, resnet_no_att, transformer)
python benchmark/models_comparison/train_eval.py --model resnet50 --epochs 30
python benchmark/models_comparison/train_eval.py --model resnet_no_att --epochs 30
python benchmark/models_comparison/train_eval.py --model transformer --epochs 30
```

### 2. Sequence Perturbation and In Silico Saturation Mutagenesis (`benchmark/perturbation_test.py`)

Assesses motif dependence via GC-preserved sequence shuffling (default: `20000` sequences) and single-nucleotide saturation mutagenesis (default: `500` sequences).

```bash
python benchmark/perturbation_test.py \
    --task all \
    --model models/best_model.pth \
    --input data/processed/eccDNA.fa \
    --output-dir benchmark/results/perturbation
```

### 3. Spike-in Simulation Benchmark (`benchmark/run_benchmark.py`)

Runs the 10-phase spike-in evaluation pipeline comparing MicroDNA Map and Circle-Map across simulated WGS (30x linear background + 1x/5x/10x/50x circular additions) and Circle-seq (3x/15x/30x/150x circular depth + 5% linear background) datasets:

- `Phase 0`: Dependency and reference index verification (`.fai`, BWA).
- `Phase 1`: Ground-truth microDNA template generation (`generate_microdna.py`).
- `Phase 2`–`Phase 3`: Circle-seq and WGS paired-end read simulation (`simulate_circseq.py`, `simulate_wgs.py`).
- `Phase 4`–`Phase 7`: Detection runs for Circle-Map and MicroDNA Map on both modalities.
- `Phase 8`–`Phase 9`: Two-perspective interval evaluation (Recall, Precision, F1, boundary error), plotting, and Markdown report generation.

```bash
# Run full benchmark with authentic microDNA spike-ins (or config_random.yaml for GC-matched controls)
python benchmark/run_benchmark.py --config benchmark/config_real.yaml

# Run selected phases in quick mode (chr21 and chr22 only)
python benchmark/run_benchmark.py --config benchmark/config_real.yaml --quick --phase 0,1,2,5,7,8
```

### 4. Orthogonal Junction Read Rescue and Top-K Stratification (`benchmark/microdna_junction_rescuer.py`)

Queries head-to-tail split reads, soft-clipped circular closures, and everted mate pairs within candidate intervals and 1:1 length-matched flanking controls, then performs Fisher's exact tests, Mann-Whitney U tests, and progressive Top-K confidence stratification.

Key options:

- `-b, --bam`: Coordinate-sorted, indexed BAM file (use `--bam-dir` for multi-sample cohort mode).
- `-t, --target-bed`: Candidate microDNA BED file.
- `-r, --reference`: Reference genome FASTA (`.fai` indexed).
- `-o, --output-dir`: Output directory (default: `results/rescue`). Writes `{sample}_region_summary.tsv`, `{sample}_rescued_junctions.tsv`, `{sample}_matched_controls.bed`, and `{sample}_stratification_summary.{tsv,csv}` (plus cohort summaries in batch mode).
- `--min-mapq`, `--min-circle-len`, `--max-circle-len`: Alignment quality and inferred circle length bounds (defaults: `10`, `150`, `3000`).
- `--tiers`: Comma-separated Top-K percentile tiers (default: `0.01,0.05,0.10,0.20,0.50,1.00`).

```bash
python benchmark/microdna_junction_rescuer.py \
    --bam results/detect/microdna_map/cn10/aligned.sorted.bam \
    --target-bed results/detect/microdna_map/cn10/detected_microdna.bed \
    --reference refs/hg19.fa \
    --output-dir benchmark/results/rescue_cn10
```
