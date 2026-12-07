#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_microdna_map_direct.py
==========================

Directly scans reference genome sequences using the MicroDNA Map deep learning
classifier (ResNet-ConvSA) without upstream CNV/MicroScan candidate screening. Splits target
genomic regions into contiguous long segments, invokes scripts/predict.py --mode long
for cascaded sliding-window inference, and merges predictions into a standard BED file.

Differences vs. run_microdna_map.py:
  - Does not require read alignment or CNV/coverage screening
  - Scans microDNA directly from reference genome sequences
  - Serves as a CNV-independent alternative scanning mode for MicroDNA Map

Dependencies:
  - pysam (reference FASTA access)
  - scripts/predict.py and trained model checkpoint

Usage:
  python benchmark/detect/run_microdna_map_direct.py \
      --reference refs/hg19.fa \
      --output_dir benchmark/results/detect/microdna_direct \
      --model_path ./models/6.pth \
      --region chr21 \
      --limit 0.99
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import pysam

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = Path(__file__).resolve().parents[1]

DEFAULT_OUTPUT_DIR = BENCHMARK_DIR / "results" / "detect" / "microdna_direct"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "hnm3_size8_newdata.pth"
DEFAULT_LIMIT = "0.99"
DEFAULT_SEGMENT_LENGTH = 1_000_000  # 1 Mb


def parse_region(region_str: str) -> Tuple[str, int, int]:
    """
    Parse a genomic region string such as 'chr1' or 'chr1:1000-2000'.
    Returns 0-based half-open (chrom, start, end); end=None extends to chromosome end.
    """
    if ":" in region_str:
        chrom, coords = region_str.split(":", 1)
        if "-" in coords:
            start_s, end_s = coords.split("-", 1)
            return chrom, int(start_s), int(end_s)
        else:
            return chrom, int(coords), None
    else:
        return region_str, None, None


def read_region_file(bed_path: Path) -> List[Tuple[str, int, int]]:
    """Read target regions from a BED file."""
    regions = []
    with open(bed_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 3:
                regions.append((parts[0], int(parts[1]), int(parts[2])))
    return regions


def write_fasta_segments(
    fasta: pysam.FastaFile,
    chrom: str,
    start: int,
    end: int,
    segment_length: int,
    output_dir: Path,
) -> List[Path]:
    """
    Split [start, end) into chunks of segment_length and write to FASTA files.
    Header format: >chrom:seg_start-seg_end (parsed by predict.py).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    files = []
    pos = start
    while pos < end:
        seg_end = min(pos + segment_length, end)
        seg_seq = fasta.fetch(chrom, pos, seg_end).upper()
        if len(seg_seq) == 0:
            pos = seg_end
            continue
        header = f">{chrom}:{pos}-{seg_end}"
        fasta_file = output_dir / f"segment_{chrom}_{pos}_{seg_end}.fa"
        with open(fasta_file, "w") as f:
            f.write(f"{header}\n")
            for i in range(0, len(seg_seq), 80):
                f.write(seg_seq[i:i+80] + "\n")
        files.append(fasta_file)
        pos = seg_end
    return files


def run_microdna_direct(
    reference: Path,
    output_dir: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    limit: str = DEFAULT_LIMIT,
    regions: Optional[List[Tuple[str, int, int]]] = None,
    segment_length: int = DEFAULT_SEGMENT_LENGTH,
) -> Path:
    """Run the direct genome scanning workflow and return the standardized BED path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / "microdna_direct.log"
    print(f"[INFO] Output directory: {output_dir}")

    # Ensure faidx index exists
    if not (reference.parent / (reference.name + ".fai")).exists():
        print("[INFO] Building reference genome faidx index...")
        subprocess.run(["samtools", "faidx", str(reference)], check=True)

    fasta = pysam.FastaFile(str(reference))

    if not regions:
        print("[WARN] No target regions specified; scanning all chromosomes (may be very slow)")
        regions = []
        for ref in fasta.references:
            length = fasta.get_reference_length(ref)
            regions.append((ref, 0, length))

    # Split target regions into FASTA segments
    segment_dir = output_dir / "segments"
    segment_dir.mkdir(parents=True, exist_ok=True)
    for f in segment_dir.glob("*.fa"):
        f.unlink()

    total_segments = 0
    for chrom, start, end in regions:
        if chrom not in fasta.references:
            print(f"[WARN] Chromosome {chrom} not found in reference genome; skipping")
            continue
        chrom_len = fasta.get_reference_length(chrom)
        if start is None:
            start = 0
        if end is None or end > chrom_len:
            end = chrom_len
        if start >= end:
            print(f"[WARN] Invalid region {chrom}:{start}-{end}; skipping")
            continue
        print(f"[INFO] Scanning region {chrom}:{start}-{end} (length {end-start} bp)")
        files = write_fasta_segments(fasta, chrom, start, end, segment_length, segment_dir)
        total_segments += len(files)

    fasta.close()

    final_bed = output_dir / "detected_microdna_direct.bed"
    if total_segments == 0:
        print("[ERROR] No segments available to scan")
        final_bed.write_text("")
        return final_bed

    print(f"[INFO] Generated {total_segments} segment FASTA files")

    # Verify predict.py exists
    predict_script = PROJECT_ROOT / "scripts" / "predict.py"
    if not predict_script.exists():
        raise FileNotFoundError(f"predict.py not found: {predict_script}")

    # Verify checkpoint exists
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Run predict.py --mode long
    predict_output = output_dir / "predict_results"
    predict_output.mkdir(parents=True, exist_ok=True)

    print("[INFO] Running MicroDNA Map direct scan...")
    start_time = time.time()
    cmd = [
        sys.executable, str(predict_script),
        "--input", str(segment_dir),
        "--mode", "long",
        "--model", str(model_path),
        "--limit", str(limit),
        "--output-dir", str(predict_output),
    ]
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
    elapsed = time.time() - start_time

    if result.returncode != 0:
        print(f"[ERROR] Direct scan failed (exit code {result.returncode})")
        raise RuntimeError("MicroDNA Map direct scan failed")

    print(f"[INFO] Scan completed in {elapsed:.2f}s")

    # Collect and merge BED outputs
    bed_files = list(predict_output.glob("*.bed"))
    if not bed_files:
        print("[WARN] No microDNA detected (no BED files produced)")
        final_bed.write_text("")
        return final_bed

    count = 0
    with open(final_bed, "w") as out_f:
        for bed in bed_files:
            with open(bed, "r") as in_f:
                for line in in_f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) < 3:
                        continue
                    chrom, start, end = parts[0], parts[1], parts[2]
                    out_f.write(f"{chrom}\t{start}\t{end}\tmicrodna_{count}\t1.0\n")
                    count += 1

    print(f"[INFO] Merge complete: {count} records -> {final_bed}")

    with open(log_file, "a") as log:
        log.write(f"Total time: {elapsed:.2f}s, detections: {count}\n")

    return final_bed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Directly scan reference genome with MicroDNA Map (without CNV screening)"
    )
    parser.add_argument("--reference", required=True, type=Path,
                        help="Reference genome FASTA file")
    parser.add_argument("--output_dir", required=True, type=Path,
                        help="Output directory")
    parser.add_argument("--model_path", type=Path, default=DEFAULT_MODEL_PATH,
                        help="Path to model checkpoint (default: models/6.pth)")
    parser.add_argument("--limit", type=str, default=DEFAULT_LIMIT,
                        help="Probability threshold (default: 0.99)")
    parser.add_argument("--region", action="append", type=str, default=None,
                        help="Target region to scan (e.g., chr1 or chr1:1000-2000); repeatable")
    parser.add_argument("--region_file", type=Path, default=None,
                        help="BED file specifying scan regions (combinable with --region)")
    parser.add_argument("--segment_length", type=int, default=DEFAULT_SEGMENT_LENGTH,
                        help=f"Segment length for splitting (default: {DEFAULT_SEGMENT_LENGTH})")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.reference.exists():
        print(f"[ERROR] Reference genome file not found: {args.reference}")
        sys.exit(1)

    regions = []
    if args.region:
        for region_str in args.region:
            chrom, start, end = parse_region(region_str)
            regions.append((chrom, start, end))
    if args.region_file:
        if args.region_file.exists():
            regions.extend(read_region_file(args.region_file))
        else:
            print(f"[ERROR] region_file not found: {args.region_file}")
            sys.exit(1)

    try:
        detected_bed = run_microdna_direct(
            reference=args.reference,
            output_dir=args.output_dir,
            model_path=args.model_path,
            limit=args.limit,
            regions=regions if regions else None,
            segment_length=args.segment_length,
        )
        print(f"\n[INFO] Direct scan completed; result BED: {detected_bed}")
    except Exception as e:
        print(f"[ERROR] Execution failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()