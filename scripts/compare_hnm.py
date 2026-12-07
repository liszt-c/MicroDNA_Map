#!/usr/bin/env python3
"""Compare prediction probability distributions before and after online hard negative mining (HNM).

Usage:
  python scripts/compare_hnm.py --task all --model-base models/base.pth --model-hnm models/best_model.pth
  python scripts/compare_hnm.py --task plot --csv-base results/metrics/hnm_comparison/Baseline_predictions.csv --csv-hnm results/metrics/hnm_comparison/HNM_Model_predictions.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure project root is on sys.path for direct script execution
sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import MODEL_DIR, METRICS_DIR, DEFAULT_BATCH_SIZE, NUM_WORKERS, PROCESSED_DATA_DIR
from src.model import ResNetSelfAttention
from src.dataloader import build_full_loader, ECC_LABEL
from src.utils import setup_logger

logger = setup_logger('compare_hnm')


def torch_load_compat(path: Path, device):
    """Load PyTorch checkpoints across versions with or without weights_only support."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_model(model_path: Path, device):
    """Load a ResNet-ConvSA checkpoint onto `device` in eval mode."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    model = ResNetSelfAttention()
    ckpt = torch_load_compat(model_path, device)

    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state = ckpt['state_dict']
    elif isinstance(ckpt, dict):
        state = ckpt
    else:
        state = ckpt.state_dict()

    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model


def infer_and_save_csv(model, loader, dataset, device, output_csv: Path):
    """Run unshuffled inference across `loader` and export (Name, Label, Probability, Class) to CSV."""
    logger.info(f"Starting inference... Saving to {output_csv.name}")
    
    names = []
    labels = []
    probs = []
    
    global_idx = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            outputs = model(inputs)
            
            # Positive class (eccDNA = 1) probability
            batch_probs = torch.softmax(outputs, dim=1)[:, ECC_LABEL].cpu().numpy()
            batch_labels = targets.numpy()
            
            for i in range(len(batch_probs)):
                if hasattr(dataset, 'n_ecc'):
                    if global_idx < dataset.n_ecc:
                        header = dataset.ecc_ds.headers[global_idx]
                    else:
                        header = dataset.other_ds.headers[global_idx - dataset.n_ecc]
                else:
                    header = dataset.headers[global_idx]
                
                names.append(header)
                labels.append(batch_labels[i])
                probs.append(batch_probs[i])
                global_idx += 1
                
    df = pd.DataFrame({
        'Name': names,
        'Label': labels,
        'Probability': probs
    })
    
    df['Class'] = df['Label'].map({0: 'otherDNA (Negative)', 1: 'eccDNA (Positive)'})
    df.to_csv(output_csv, index=False, encoding='utf-8')
    logger.info(f"Inference complete. Saved {len(df)} records to {output_csv}")
    return df


def plot_kde_comparisons(df_base: pd.DataFrame, df_hnm: pd.DataFrame, output_pdf: Path, 
                         name_base: str, name_hnm: str):
    """Plot 2x2 KDE probability distributions and log summary statistics."""
    logger.info("Generating KDE distribution plots...")

    pos_base = df_base[df_base['Label'] == 1]['Probability']
    neg_base = df_base[df_base['Label'] == 0]['Probability']
    pos_hnm = df_hnm[df_hnm['Label'] == 1]['Probability']
    neg_hnm = df_hnm[df_hnm['Label'] == 0]['Probability']

    logger.info("-" * 40)
    logger.info("Positive Samples (eccDNA) Analysis:")
    logger.info(f"  {name_base} Total Positives: {len(pos_base)}")
    logger.info(f"  {name_base} Positives > 0.5 (Recall): {(pos_base > 0.5).sum()} ({(pos_base > 0.5).mean():.2%})")
    logger.info(f"  {name_hnm} Positives > 0.5 (Recall): {(pos_hnm > 0.5).sum()} ({(pos_hnm > 0.5).mean():.2%})")

    logger.info("-" * 40)
    logger.info("Negative Samples (otherDNA) Tail Analysis:")
    logger.info(f"  {name_base} Total Negatives: {len(neg_base)}")
    logger.info(f"  {name_base} Negatives > 0.5 (False Pos): {(neg_base > 0.5).sum()} ({(neg_base > 0.5).mean():.2%})")
    logger.info(f"  {name_hnm} Negatives > 0.5 (False Pos): {(neg_hnm > 0.5).sum()} ({(neg_hnm > 0.5).mean():.2%})")
    logger.info("-" * 40)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    color_neg = "steelblue"
    color_pos = "darkorange"

    # Panel (0, 0): Baseline overall distribution
    ax = axes[0, 0]
    sns.kdeplot(data=df_base[df_base['Label'] == 0], x='Probability', 
                fill=True, color=color_neg, label='Negative', ax=ax, clip=(0, 1))
    sns.kdeplot(data=df_base[df_base['Label'] == 1], x='Probability', 
                fill=True, color=color_pos, label='Positive', ax=ax, clip=(0, 1))
    ax.axvline(0.5, color='black', linestyle='--', alpha=0.3)
    ax.set_title(f"{name_base} Distribution")
    ax.set_xlim(0, 1)
    ax.legend()

    # Panel (0, 1): HNM overall distribution
    ax = axes[0, 1]
    sns.kdeplot(data=df_hnm[df_hnm['Label'] == 0], x='Probability', 
                fill=True, color=color_neg, label='Negative', ax=ax, clip=(0, 1))
    sns.kdeplot(data=df_hnm[df_hnm['Label'] == 1], x='Probability', 
                fill=True, color=color_pos, label='Positive', ax=ax, clip=(0, 1))
    ax.axvline(0.5, color='black', linestyle='--', alpha=0.3)
    ax.set_title(f"{name_hnm} Distribution")
    ax.set_xlim(0, 1)
    ax.legend()

    # Panel (1, 0): Negative tail comparison
    ax = axes[1, 0]
    sns.kdeplot(data=df_base[df_base['Label'] == 0], x='Probability', 
                fill=True, color="gray", alpha=0.3, label=f'{name_base} Negatives', ax=ax, clip=(0, 1))
    sns.kdeplot(data=df_hnm[df_hnm['Label'] == 0], x='Probability', 
                fill=False, color="red", linewidth=2, label=f'{name_hnm} Negatives', ax=ax, clip=(0, 1))
    ax.axvline(0.5, color='black', linestyle='--', alpha=0.5)
    ax.set_title("Negative Samples Tail Comparison (False Positives)")
    ax.set_xlim(0, 1)
    ax.legend()

    # Panel (1, 1): Positive calibration comparison
    ax = axes[1, 1]
    sns.kdeplot(data=df_base[df_base['Label'] == 1], x='Probability', 
                fill=True, color="gray", alpha=0.3, label=f'{name_base} Positives', ax=ax, clip=(0, 1))
    sns.kdeplot(data=df_hnm[df_hnm['Label'] == 1], x='Probability', 
                fill=False, color="green", linewidth=2, label=f'{name_hnm} Positives', ax=ax, clip=(0, 1))
    ax.axvline(0.5, color='black', linestyle='--', alpha=0.5)
    ax.set_title("Positive Samples Comparison (Recall & Calibration)")
    ax.set_xlim(0, 1)
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_pdf, format='pdf', bbox_inches='tight')
    plt.close()
    logger.info(f"Plot saved successfully to {output_pdf}")


def main():
    p = argparse.ArgumentParser(description="Compare models with and without Hard Negative Mining")
    p.add_argument('--task', choices=['infer', 'plot', 'all'], default='all',
                   help="Execution mode: 'infer' (export CSVs), 'plot' (render KDE from CSVs), or 'all'")

    p.add_argument('--model-base', default=None, help="Path to baseline model checkpoint (without HNM)")
    p.add_argument('--model-hnm', default=None, help="Path to HNM-optimized model checkpoint")
    p.add_argument('--batch-size', type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument('--num-workers', type=int, default=NUM_WORKERS)

    p.add_argument('--csv-base', type=Path, default=None, help="Path to baseline prediction CSV (for plot mode)")
    p.add_argument('--csv-hnm', type=Path, default=None, help="Path to HNM prediction CSV (for plot mode)")
    p.add_argument('--name-base', default="Baseline", help="Display label and filename prefix for baseline model")
    p.add_argument('--name-hnm', default="HNM_Model", help="Display label and filename prefix for HNM model")
    p.add_argument('--output-dir', type=Path, default=METRICS_DIR / "hnm_comparison")
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    csv_base_path = args.csv_base if args.csv_base else args.output_dir / f"{args.name_base}_predictions.csv"
    csv_hnm_path = args.csv_hnm if args.csv_hnm else args.output_dir / f"{args.name_hnm}_predictions.csv"
    plot_out_path = args.output_dir / "hnm_density_comparison.pdf"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.task in ['infer', 'all']:
        if not args.model_base or not args.model_hnm:
            logger.error("Task 'infer' requires both --model-base and --model-hnm to be provided.")
            sys.exit(1)
            
        logger.info("Executing Task: Inference")
        loader, dataset = build_full_loader(batch_size=args.batch_size, num_workers=args.num_workers)

        logger.info(f"Loading Baseline model: {args.model_base}")
        model_base = load_model(Path(args.model_base), device)
        infer_and_save_csv(model_base, loader, dataset, device, csv_base_path)
        del model_base
        torch.cuda.empty_cache()

        logger.info(f"Loading HNM model: {args.model_hnm}")
        model_hnm = load_model(Path(args.model_hnm), device)
        infer_and_save_csv(model_hnm, loader, dataset, device, csv_hnm_path)
        del model_hnm
        torch.cuda.empty_cache()

    if args.task in ['plot', 'all']:
        logger.info("Executing Task: Plotting")
        if not csv_base_path.exists() or not csv_hnm_path.exists():
            logger.error(f"Missing CSV files for plotting. Ensure they exist or run task 'infer' first.\n"
                         f"Checked: {csv_base_path} and {csv_hnm_path}")
            sys.exit(1)
            
        df_base = pd.read_csv(csv_base_path)
        df_hnm = pd.read_csv(csv_hnm_path)
        
        plot_kde_comparisons(df_base, df_hnm, plot_out_path, args.name_base, args.name_hnm)
        logger.info(f"Plot task completed. Outputs are in: {args.output_dir}")


if __name__ == "__main__":
    main()