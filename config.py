#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Central configuration for MicroDNA Map paths, model hyperparameters,
balanced chromosome-grouped 5-fold cross-validation splits, cascaded sliding-window
parameters, MicroScan thresholds, and external bioinformatics binaries.
"""

from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent

# Sequence data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Reference genome and CNVkit baseline paths
REFS_DIR = PROJECT_ROOT / "refs"
HG19_FA = REFS_DIR / "hg19.fa"
CNVKIT_REF_CNN = REFS_DIR / "cnvkit_ref.cnn"

# Checkpoints and output directories
MODEL_DIR = PROJECT_ROOT / "models"
CV_MODEL_DIR = MODEL_DIR / "cv"
RESULTS_DIR = PROJECT_ROOT / "results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
METRICS_DIR = RESULTS_DIR / "metrics"
CNVKIT_TEMP_DIR = RESULTS_DIR / "cnvkit_temp"
MICRO_COVERAGE_TEMP_DIR = RESULTS_DIR / "micro_coverage_temp"

# Ensure standard workspace directories exist (safe across concurrent processes)
for _dir in [
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    REFS_DIR,
    MODEL_DIR,
    CV_MODEL_DIR,
    RESULTS_DIR,
    PREDICTIONS_DIR,
    METRICS_DIR,
    CNVKIT_TEMP_DIR,
    MICRO_COVERAGE_TEMP_DIR,
]:
    _dir.mkdir(parents=True, exist_ok=True)

# Default training hyperparameters
DEFAULT_BATCH_SIZE = 256
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_WEIGHT_DECAY = 1e-3
DEFAULT_STEP_SIZE = 5            # LR scheduler decay interval (epochs)
DEFAULT_GAMMA = 0.6              # LR scheduler multiplicative decay factor
DEFAULT_FLOODING_B = 0.0001      # Flooding regularization level (0 disables)

# Online hard negative mining (HNM) parameters
DEFAULT_BASE_EPOCHS = 30         # Base training stage epochs
DEFAULT_HNM_ROUNDS = 1           # Number of HNM resampling rounds (0 disables)
DEFAULT_HNM_EPOCHS = 20          # Additional epochs per HNM round
DEFAULT_HNM_THRESHOLD = 0.1      # Probability cutoff for flagging hard negatives
DEFAULT_HNM_KEEP_EASY = 0.1      # Fraction of easy negatives retained to prevent forgetting

SEQUENCE_LENGTH = 400
NUM_CLASSES = 2
RANDOM_SEED = 42
NUM_WORKERS = 4

# ResNet-ConvSA architecture parameter (overridden in ablation studies)
LAYER_SIZE = 8                   # Base channel width C0

# Balanced chromosome-grouped 5-fold cross-validation splits (24 human chromosomes)
NUM_CV_FOLDS = 5
CHROM_FOLDS = [
    ["chr1", "chr11", "chr18", "chr19"],                 # Fold 1
    ["chr2", "chr12", "chr17", "chr20"],                 # Fold 2
    ["chr3", "chr9", "chr16", "chr21", "chrY"],          # Fold 3
    ["chr4", "chr7", "chr14", "chr15", "chr22"],         # Fold 4
    ["chr5", "chr6", "chr8", "chr10", "chr13", "chrX"],  # Fold 5
]

# Cascaded sliding-window discriminator parameters
SLIDE_STEP1 = 10                 # Primary sliding-window step size (bp)
SLIDE_WINDOW2 = 10               # Secondary smoothing window span (primary steps)
SLIDE_STEP2 = 3                  # Secondary smoothing window stride (primary steps)

# Micro-scale read-depth pre-scanning parameters (MicroScan)
DEFAULT_MICRO_WINDOW_SIZE = 200              # Micro-window span (bp)
DEFAULT_MICRO_STEP_SIZE = 100                # Micro-window step size (bp; 50% overlap)
DEFAULT_MICRO_FOLD_CHANGE = 1.15             # Primary fold-change enrichment threshold
DEFAULT_MICRO_EXEMPT_FOLD_CHANGE = 1.5       # High-confidence single-window exemption threshold
DEFAULT_MICRO_RELAX_RATIO = 0.5              # Adjacent-window relaxation ratio
DEFAULT_MICRO_MIN_LEN = 150                  # Minimum candidate interval length (bp)
DEFAULT_MICRO_MAX_LEN = 1000                 # Maximum aligned read span (bp)
DEFAULT_MICRO_CLUSTER_MAX_LEN = 5000         # Maximum stitched cluster span (bp)
DEFAULT_MICRO_LOCAL_BASELINE_WINDOW = 20000  # Local rolling baseline window (bp)
DEFAULT_MICRO_GC_CORRECTION = True           # Enable empirical GC-stratified normalization

# External bioinformatics tool commands
BWA = "bwa"
SAMTOOLS = "samtools"
CNVKIT = "cnvkit.py"