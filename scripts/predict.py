"""ResNet-ConvSA inference runner with cascaded sliding-window discrimination.

Supports fixed-length (400 bp) batch scoring and continuous sliding-window scanning
with optional 5-fold soft-voting ensemble inference.

Usage:
  python scripts/predict.py --input data/test_short.fa --mode short --batch-size 512
  python scripts/predict.py --input data/test_long.fa --mode long --model models/cv --limit 0.75
"""
import argparse
import sys
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import torch
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import (
    MODEL_DIR, PREDICTIONS_DIR, SEQUENCE_LENGTH,
    SLIDE_STEP1, SLIDE_WINDOW2, SLIDE_STEP2, CV_MODEL_DIR
)
from src.model import ResNetSelfAttention
from src.dataprocess import (
    encode_sequence, encode_sequence_full, clean_sequence, parse_fasta_header
)
from src.utils import setup_logger, iter_fasta_file, StageTimer, configure_cpu_threads
from numpy.lib.stride_tricks import sliding_window_view

logger = setup_logger('predict')

STEP1 = SLIDE_STEP1
WINDOW2 = SLIDE_WINDOW2
STEP2 = SLIDE_STEP2


def torch_load_compat(path: Path, device):
    """Load PyTorch checkpoints across versions with or without weights_only support."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


class EnsembleModel(torch.nn.Module):
    """Soft-voting ensemble wrapper over 5-fold CV ResNet-ConvSA models."""
    def __init__(self, models: List[torch.nn.Module]):
        super().__init__()
        self.models = torch.nn.ModuleList(models)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accumulate softmax probabilities in-place to minimize stack memory overhead
        n_models = len(self.models)
        if n_models == 0:
            raise ValueError("EnsembleModel contains no sub-models.")
        avg_probs = None
        for m in self.models:
            p = torch.softmax(m(x), dim=1)
            if avg_probs is None:
                avg_probs = p
            else:
                avg_probs = avg_probs + p
        if n_models > 1:
            avg_probs = avg_probs / float(n_models)
        # Return log-probabilities so downstream torch.softmax(dim=1) yields average probabilities
        return torch.log(avg_probs + 1e-9)


def load_single_model(model_path: Path, device, optimize_for_cpu: bool = True) -> Tuple[torch.nn.Module, int]:
    """Load a single model checkpoint with optional CPU TorchScript operator fusion."""
    ckpt = torch_load_compat(model_path, device)
    ecc_class_index = 1
    layer_size = 8

    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state = ckpt['state_dict']
        if 'layer_size' in ckpt:
            layer_size = ckpt['layer_size']
        conv = str(ckpt.get('label_convention', ''))
        if 'eccdna=0' in conv.lower():
            ecc_class_index = 0
    elif isinstance(ckpt, dict):
        state = ckpt
    else:
        ckpt.to(device)
        ckpt.eval()
        return ckpt, 0

    if 'shared_layers.0.weight' in state:
        layer_size = state['shared_layers.0.weight'].shape[0]

    model = ResNetSelfAttention(layer_size=layer_size)
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()

    if device.type == "cpu" and optimize_for_cpu:
        try:
            example_input = torch.randn(256, 4, SEQUENCE_LENGTH, device=device)
            traced = torch.jit.trace(model, example_input)
            frozen = torch.jit.freeze(traced)
            model = frozen
            logger.info(f"Model {getattr(model_path, 'name', 'model')} optimized via TorchScript (BatchNorm fused into Conv1D).")
        except Exception as e:
            logger.warning(f"TorchScript optimization skipped for {getattr(model_path, 'name', 'model')}: {e}")

    return model, ecc_class_index


def load_model(model_path_or_dir: Union[str, Path], device, optimize_for_cpu: bool = True) -> Tuple[torch.nn.Module, int]:
    """Load either a single checkpoint (.pth) or a CV checkpoint directory as an ensemble."""
    target = Path(model_path_or_dir)
    if not target.exists():
        raise FileNotFoundError(f"Model path does not exist: {target}")

    if target.is_dir():
        pth_files = sorted(list(target.glob("fold*_best_model.pth")) or list(target.glob("best_model_fold*.pth")) or list(target.glob("*.pth")))
        if not pth_files:
            raise FileNotFoundError(f"No .pth weights found in directory: {target}")
        if len(pth_files) == 1:
            logger.info(f"Loading single checkpoint from directory: {pth_files[0].name}")
            return load_single_model(pth_files[0], device, optimize_for_cpu=optimize_for_cpu)

        logger.info(f"Assembling 5-Fold Ensemble Model from {len(pth_files)} checkpoints in {target.name}...")
        models = []
        ecc_idx = 1
        for p in pth_files:
            m, ecc_idx = load_single_model(p, device, optimize_for_cpu=False)
            models.append(m)
        ensemble = EnsembleModel(models)
        ensemble.to(device)
        ensemble.eval()

        if device.type == "cpu" and optimize_for_cpu:
            try:
                example_input = torch.randn(256, 4, SEQUENCE_LENGTH, device=device)
                traced_ens = torch.jit.trace(ensemble, example_input)
                frozen_ens = torch.jit.freeze(traced_ens)
                logger.info(f"5-Fold Ensemble Model ({len(models)} folds) unified & optimized via TorchScript (fused static graph).")
                return frozen_ens, ecc_idx
            except Exception as e:
                logger.warning(f"TorchScript optimization skipped for ensemble: {e}")

        logger.info(f"Ensemble successfully constructed ({len(models)} models).")
        return ensemble, ecc_idx
    else:
        return load_single_model(target, device, optimize_for_cpu=optimize_for_cpu)


def merge_overlapping_regions(regions: List[Union[Tuple[int, int], Tuple[int, int, float]]], gap_tolerance: int = 0) -> List[Any]:
    """Merge overlapping or adjacent candidate intervals, retaining the maximum score."""
    if not regions:
        return []
    sorted_regions = sorted(regions, key=lambda r: r[0])
    merged = [sorted_regions[0]]
    for item in sorted_regions[1:]:
        start = item[0]
        end = item[1]
        sc = item[2] if len(item) == 3 else 1.0

        prev = merged[-1]
        prev_start = prev[0]
        prev_end = prev[1]
        prev_sc = prev[2] if len(prev) == 3 else 1.0

        if start <= prev_end + gap_tolerance:
            new_end = max(prev_end, end)
            new_sc = max(prev_sc, sc)
            if len(prev) == 3 or len(item) == 3:
                merged[-1] = (prev_start, new_end, new_sc)
            else:
                merged[-1] = (prev_start, new_end)
        else:
            merged.append(item)
    return merged


def _write_fasta_record(ff, hdr: str, seq: str, line_width: int = 70):
    ff.write(hdr + "\n")
    for i in range(0, len(seq), line_width):
        ff.write(seq[i : i + line_width] + "\n")


class SequenceTracker:
    """Tracks sliding-window probability profiles using strided one-hot views packed for batching."""
    def __init__(self, rec_idx: int, header: str, seq_raw: str):
        self.rec_idx = rec_idx
        self.header = header
        self.seq_clean = clean_sequence(seq_raw)
        self.n = len(self.seq_clean)
        self.chrom_info = parse_fasta_header(header)
        
        if self.n >= SEQUENCE_LENGTH:
            self.num_windows = (self.n - SEQUENCE_LENGTH) // STEP1 + 1
            full_onehot = encode_sequence_full(self.seq_clean)
            views = sliding_window_view(full_onehot, window_shape=SEQUENCE_LENGTH, axis=1)
            views_stepped = views[:, :self.num_windows * STEP1:STEP1, :]
            self.all_windows = np.ascontiguousarray(views_stepped.transpose(1, 0, 2))
        else:
            self.num_windows = 1
            self.all_windows = encode_sequence(self.seq_clean)[None, ...]

        self.probs = np.zeros(self.num_windows, dtype=np.float32)
        self.filled_windows = 0

    def get_window_seq(self, win_idx: int) -> np.ndarray:
        return self.all_windows[win_idx]

    def is_complete(self) -> bool:
        return self.filled_windows >= self.num_windows


def finalize_sequence_regions(tracker: SequenceTracker, limit: float, min_region_len: int, do_merge: bool):
    """Apply secondary moving-average pooling and thresholding to localize candidate intervals."""
    n = tracker.n
    probs = np.asarray(tracker.probs, dtype=np.float32)

    if n < SEQUENCE_LENGTH:
        if probs[0] >= limit:
            return [(0, n, float(probs[0]))], tracker.seq_clean, tracker.chrom_info
        return [], tracker.seq_clean, tracker.chrom_info

    if len(probs) < WINDOW2:
        smoothed = probs.copy()
    else:
        num_win2 = (len(probs) - WINDOW2) // STEP2 + 1
        smoothed = np.zeros(num_win2, dtype=np.float32)
        for j in range(num_win2):
            s = j * STEP2
            e = s + WINDOW2
            smoothed[j] = np.mean(probs[s:e])

    binary = (smoothed >= limit).astype(np.int8)
    raw_regions = []
    in_region = False
    left = 0
    for idx, val in enumerate(binary):
        if val == 1 and not in_region:
            in_region = True
            left = idx
        elif val == 0 and in_region:
            in_region = False
            raw_regions.append((left, idx))
    if in_region:
        raw_regions.append((left, len(binary)))

    final_regions = []
    for l, r in raw_regions:
        win_start_idx = l * STEP2
        win_end_idx = (r - 1) * STEP2
        seq_start = max(0, win_start_idx * STEP1)
        seq_end = min(n, win_end_idx * STEP1 + SEQUENCE_LENGTH)
        if (seq_end - seq_start) >= min_region_len:
            reg_score = float(np.mean(smoothed[l:r])) if r > l else float(smoothed[l])
            final_regions.append((seq_start, seq_end, reg_score))

    if do_merge:
        final_regions = merge_overlapping_regions(final_regions, gap_tolerance=0)

    return final_regions, tracker.seq_clean, tracker.chrom_info


def predict_long_single(
    header: str,
    seq_raw: str,
    model: torch.nn.Module,
    device,
    ecc_class_index: int = 1,
    limit: float = 0.75,
    batch_size: int = 512,
    min_region_len: int = 150,
    do_merge: bool = True,
) -> Tuple[List[Any], str, dict]:
    """Run cascaded sliding-window inference on a single continuous sequence."""
    tracker = SequenceTracker(0, header, seq_raw)
    if tracker.num_windows == 0:
        return [], tracker.seq_clean, tracker.chrom_info

    all_windows = tracker.all_windows
    probs_list = []

    with torch.inference_mode():
        for i in range(0, len(all_windows), batch_size):
            chunk = all_windows[i : i + batch_size]
            tensor = torch.from_numpy(chunk).float().to(device)
            outputs = model(tensor)
            chunk_probs = torch.softmax(outputs, dim=1)[:, ecc_class_index].cpu().numpy()
            probs_list.extend(chunk_probs)

    tracker.probs = np.array(probs_list, dtype=np.float32)
    tracker.filled_windows = tracker.num_windows

    regions, seq_clean, chrom_info = finalize_sequence_regions(
        tracker, limit=limit, min_region_len=min_region_len, do_merge=do_merge
    )
    return regions, seq_clean, chrom_info


def predict_long_batched_stream(
    fasta_records,
    model: torch.nn.Module,
    device,
    ecc_class_index: int = 1,
    limit: float = 0.75,
    batch_size: Optional[int] = None,
    min_region_len: int = 150,
    do_merge: bool = True,
):
    """Stream sliding-window predictions across multiple sequences with cross-sequence batching.

    Pools windows across consecutive candidate records into full batches (default 1024 on GPU,
    256 on CPU) while yielding finalized intervals in input order.
    """
    if batch_size is None or batch_size <= 0:
        batch_size = 1024 if device.type == "cuda" else 256

    batch_slices = []
    batch_routes = []
    curr_batch_windows = 0
    completed_dict = {}
    next_yield_idx = 0
    rec_counter = 0

    def _flush_batch():
        nonlocal curr_batch_windows
        if not batch_slices:
            return
        if len(batch_slices) == 1:
            batch_arr = batch_slices[0]
        else:
            batch_arr = np.concatenate(batch_slices, axis=0)

        tensor = torch.from_numpy(batch_arr).float().to(device)
        with torch.inference_mode():
            outputs = model(tensor)
            batch_probs = torch.softmax(outputs, dim=1)[:, ecc_class_index].cpu().numpy()

        offset = 0
        for tr, ws, we in batch_routes:
            cnt = we - ws
            tr.probs[ws:we] = batch_probs[offset : offset + cnt]
            tr.filled_windows += cnt
            offset += cnt
            if tr.is_complete():
                regions, seq_clean, chrom_info = finalize_sequence_regions(
                    tr, limit=limit, min_region_len=min_region_len, do_merge=do_merge
                )
                completed_dict[tr.rec_idx] = (regions, seq_clean, chrom_info, tr.rec_idx)

        batch_slices.clear()
        batch_routes.clear()
        curr_batch_windows = 0

    for header, seq_raw in fasta_records:
        tracker = SequenceTracker(rec_counter, header, seq_raw)
        num_w = tracker.num_windows
        windows = tracker.all_windows
        w_start = 0

        while w_start < num_w:
            needed = batch_size - curr_batch_windows
            avail = num_w - w_start
            take = min(needed, avail)

            batch_slices.append(windows[w_start : w_start + take])
            batch_routes.append((tracker, w_start, w_start + take))
            curr_batch_windows += take
            w_start += take

            if curr_batch_windows >= batch_size:
                _flush_batch()
                while next_yield_idx in completed_dict:
                    yield completed_dict.pop(next_yield_idx)
                    next_yield_idx += 1

        rec_counter += 1

    if curr_batch_windows > 0:
        _flush_batch()

    while next_yield_idx in completed_dict:
        yield completed_dict.pop(next_yield_idx)
        next_yield_idx += 1


def process_short_batched(fa_file: Path, output_dir: Path, model, device, ecc_class_index: int, batch_size: int):
    tsv_path = output_dir / f"{fa_file.stem}_short_results.tsv"
    timer = StageTimer(name=fa_file.stem, title=f"Short Inference Timing: {fa_file.name}")
    n_rec = 0
    batch_headers, batch_seqs = [], []

    with timer.track("1. Fixed-Length Scoring & TSV Export", note=f"batch_size={batch_size}"):
        with open(tsv_path, 'w', encoding='utf-8') as tf:
            tf.write("header\teccDNA_prob\n")
            for header, seq in iter_fasta_file(fa_file):
                batch_headers.append(header)
                batch_seqs.append(encode_sequence(seq))

                if len(batch_seqs) >= batch_size:
                    tensor = torch.from_numpy(np.array(batch_seqs)).float().to(device)
                    with torch.inference_mode():
                        outputs = model(tensor)
                        probs = torch.softmax(outputs, dim=1)[:, ecc_class_index].cpu().numpy()
                    for h, p in zip(batch_headers, probs):
                        tf.write(f"{h}\t{p:.6f}\n")
                    n_rec += len(batch_headers)
                    batch_headers, batch_seqs = [], []

            if batch_seqs:
                tensor = torch.from_numpy(np.array(batch_seqs)).float().to(device)
                with torch.inference_mode():
                    outputs = model(tensor)
                    probs = torch.softmax(outputs, dim=1)[:, ecc_class_index].cpu().numpy()
                for h, p in zip(batch_headers, probs):
                    tf.write(f"{h}\t{p:.6f}\n")
                n_rec += len(batch_headers)

    logger.info(f"Short results ({n_rec} records) -> {tsv_path}")
    timer.print_summary(logger=logger)
    timer_tsv = output_dir / f"{fa_file.stem}_short_timing_summary.tsv"
    timer.export_tsv(timer_tsv)
    logger.info(f"  Timing report -> {timer_tsv}")


def process_long_batched(fa_file: Path, output_dir: Path, model, device, ecc_class_index: int, args):
    bed_path = output_dir / f"{fa_file.stem}.bed"
    fasta_path = output_dir / f"{fa_file.stem}_candidates.fasta"
    timer = StageTimer(name=fa_file.stem, title=f"Inference Timing: {fa_file.name}")
    do_merge = not args.no_merge
    cand_counter = 0

    with timer.track("1. Streaming Sliding-Window Inference & Output", note=f"batch={args.batch_size}, limit={args.limit}"):
        with open(bed_path, 'w', encoding='utf-8') as bf, open(fasta_path, 'w', encoding='utf-8') as ff:
            pbar = tqdm(desc=f"Streaming {fa_file.name}", unit="seq")
            for regions, seq_clean, chrom_info, rec_idx in predict_long_batched_stream(
                iter_fasta_file(fa_file),
                model,
                device,
                ecc_class_index=ecc_class_index,
                limit=args.limit,
                batch_size=args.batch_size,
                min_region_len=args.min_region_len,
                do_merge=do_merge,
            ):
                chrom = chrom_info.get('chrom', '') or f"seq{rec_idx}"
                base_offset = max(0, chrom_info.get('start', 1) - 1) if chrom_info.get('has_position', False) else 0

                for item in regions:
                    if len(item) == 3:
                        rs, re, sc = item
                    else:
                        rs, re = item
                        sc = 1.0
                    cand_counter += 1
                    abs_s = base_offset + rs
                    abs_e = base_offset + re
                    cand_name = f"candidate_{cand_counter}_{chrom}:{abs_s}-{abs_e}"
                    bf.write(f"{chrom}\t{max(0, abs_s)}\t{abs_e}\t{cand_name}\t{sc:.4f}\n")
                    fasta_hdr = f">{cand_name}|score={sc:.4f}"
                    _write_fasta_record(ff, fasta_hdr, seq_clean[rs:re])

                bf.flush()
                ff.flush()
                pbar.update(1)
            pbar.close()

    logger.info(f"{fa_file.name}: {cand_counter} candidate(s) logged -> {bed_path}")
    timer.print_summary(logger=logger)
    timer_tsv = output_dir / f"{fa_file.stem}_timing_summary.tsv"
    timer.export_tsv(timer_tsv)
    logger.info(f"  Timing report -> {timer_tsv}")


def main():
    p = argparse.ArgumentParser(description="MicroDNA Map Prediction Runner")
    p.add_argument('--input', required=True, help="Input FASTA file or directory")
    p.add_argument('--mode', choices=['short', 'long'], default='long')
    p.add_argument('--model', default=None, help="Path to model checkpoint (.pth) or CV directory")
    p.add_argument('--limit', type=float, default=0.75)
    p.add_argument('--threads', type=int, default=None, help="CPU inference threads (clamped to physical cores by default)")
    p.add_argument('--batch-size', type=int, default=None, help="Inference batch size (adaptive default: GPU=1024, CPU=256)")
    p.add_argument('--min-region-len', type=int, default=150)
    p.add_argument('--no-merge', action='store_true')
    p.add_argument('--no-freeze', action='store_true', help="Disable CPU TorchScript tracing and operator fusion")
    p.add_argument('--output-dir', default=str(PREDICTIONS_DIR))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        configure_cpu_threads(args.threads, logger=logger)

    batch_size = args.batch_size
    if batch_size is None or batch_size <= 0:
        batch_size = 1024 if device.type == "cuda" else 256
    args.batch_size = batch_size

    optimize_for_cpu = not args.no_freeze
    has_cv_weights = CV_MODEL_DIR.exists() and (any(CV_MODEL_DIR.glob("*.pth")) or any(CV_MODEL_DIR.glob("fold*.pth")))
    model_target = Path(args.model) if args.model else (CV_MODEL_DIR if has_cv_weights else MODEL_DIR / "best_model.pth")
    model, ecc_class_index = load_model(model_target, device, optimize_for_cpu=optimize_for_cpu)

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fa_files = [input_path] if input_path.is_file() else sorted(list(input_path.glob("*.fa")) + list(input_path.glob("*.fasta")))
    for fa_file in fa_files:
        logger.info(f"Processing {fa_file.name} [Mode: {args.mode}] (device={device.type}, batch_size={batch_size}) ...")
        if args.mode == 'short':
            process_short_batched(fa_file, output_dir, model, device, ecc_class_index, batch_size)
        else:
            process_long_batched(fa_file, output_dir, model, device, ecc_class_index, args)


if __name__ == '__main__':
    main()