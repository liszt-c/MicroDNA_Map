#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_circlemmap.py
=================

Wrapper for the Circle-Map eccDNA detection pipeline:
1. BWA alignment
2. Generation of query-name-sorted and coordinate-sorted BAMs
3. Circle-Map ReadExtractor
4. Candidate BAM coordinate sorting and indexing
5. Circle-Map Realign
6. Conversion to standardized BED output

Usage:
    python benchmark/detect/run_circlemmap.py --r1 sample_R1.fastq --r2 sample_R2.fastq --reference refs/hg19.fa --output_dir results/circlemmap
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

BENCHMARK_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = BENCHMARK_DIR / "results" / "detect" / "circlemmap"

CIRCLE_MAP_CMDS = ["Circle-Map", "circle", "circle_map"]

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def check_tool(tool: str) -> Optional[str]:
    path = shutil.which(tool)
    if path is None:
        logger.error(f"Executable not found: {tool}")
    return path


def find_circle_map() -> Optional[str]:
    for cmd in CIRCLE_MAP_CMDS:
        path = shutil.which(cmd)
        if path:
            return path
    return None


def run_command(cmd: str, description: str, cwd: Optional[Path] = None) -> int:
    logger.info(f"Executing: {cmd}")
    result = subprocess.run(
        f"set -o pipefail; {cmd}",
        shell=True,
        executable="/bin/bash",
        capture_output=True,
        text=True,
        cwd=str(cwd) if cwd else None,
    )
    if result.returncode != 0:
        logger.error(f"{description} failed: {result.stderr}")
    else:
        logger.info(f"{description} completed")
    return result.returncode


def check_bwa_index(reference: Path) -> bool:
    """Check whether all BWA index files exist."""
    index_exts = [".amb", ".ann", ".bwt", ".pac", ".sa"]
    return all(Path(str(reference) + ext).exists() for ext in index_exts)


def build_bwa_index(reference: Path) -> None:
    """Build BWA index if missing."""
    if check_bwa_index(reference):
        logger.info(f"BWA index already exists: {reference}")
        return
    logger.info(f"Creating BWA index: {reference}")
    cmd = f"bwa index {reference}"
    if run_command(cmd, "Build BWA index") != 0:
        raise RuntimeError("Failed to build BWA index")


def align_reads(r1: Path, r2: Path, reference: Path, output_dir: Path, threads: int) -> tuple[Path, Path]:
    """
    Align reads with BWA and generate two BAM files:
    - aligned.qname.bam: sorted by read name (for ReadExtractor)
    - aligned.sorted.bam: coordinate-sorted and indexed (for Realign)
    Returns (qname_bam, sorted_bam).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    sorted_bam = output_dir / "aligned.sorted.bam"
    qname_bam = output_dir / "aligned.qname.bam"

    if not check_tool("bwa") or not check_tool("samtools"):
        raise RuntimeError("bwa and samtools are required")

    build_bwa_index(reference)

    # Align and coordinate-sort
    cmd = f"bwa mem -t {threads} {reference} {r1} {r2} | samtools sort -@{threads} -o {sorted_bam}"
    if run_command(cmd, "Alignment and coordinate sorting") != 0:
        raise RuntimeError("Alignment failed")

    # Generate query-name-sorted BAM
    cmd_qname = f"samtools sort -n -@{threads} -o {qname_bam} {sorted_bam}"
    if run_command(cmd_qname, "Query-name BAM sorting") != 0:
        raise RuntimeError("Query-name sorting failed")

    # Index coordinate-sorted BAM
    if run_command(f"samtools index {sorted_bam}", "Index coordinate-sorted BAM") != 0:
        raise RuntimeError("Failed to index coordinate-sorted BAM")

    return qname_bam, sorted_bam


def run_circle_map_readextractor(qname_bam: Path, output_dir: Path, circle_map_path: str) -> Path:
    """Run Circle-Map ReadExtractor to extract circular read candidates."""
    candidates_bam = output_dir / "circular_read_candidates.bam"
    # Circle-Map ReadExtractor joins relative paths to CWD; pass relative filenames and run inside output_dir
    qname_rel = qname_bam.name
    candidates_rel = candidates_bam.name
    cmd = f"{circle_map_path} ReadExtractor -i {qname_rel} -o {candidates_rel}"
    if run_command(cmd, "Circle-Map ReadExtractor", cwd=output_dir) != 0:
        raise RuntimeError("Circle-Map ReadExtractor failed")
    return candidates_bam


def sort_and_index_bam(input_bam: Path, output_dir: Path, threads: int) -> Path:
    """Coordinate-sort and index the candidate BAM, returning the sorted BAM path."""
    sorted_bam = output_dir / (input_bam.stem + ".sorted.bam")
    cmd = f"samtools sort -@{threads} -o {sorted_bam} {input_bam}"
    if run_command(cmd, "Sort candidate BAM") != 0:
        raise RuntimeError("Failed to sort candidate BAM")
    if run_command(f"samtools index {sorted_bam}", "Index candidate BAM") != 0:
        raise RuntimeError("Failed to index candidate BAM")
    return sorted_bam


def run_circle_map_realign(
    candidates_sorted_bam: Path,
    qname_bam: Path,
    sorted_bam: Path,
    reference: Path,
    output_dir: Path,
    circle_map_path: str,
    threads: int,
) -> Path:
    """Run Circle-Map Realign to detect circular DNA."""
    raw_output = output_dir / "circlemap_raw.bed"

    # Compute paths relative to output_dir to avoid path concatenation issues in Circle-Map
    rel_candidates = candidates_sorted_bam.relative_to(output_dir)
    rel_qname = qname_bam.relative_to(output_dir)
    rel_sorted = sorted_bam.relative_to(output_dir)

    # Resolve reference to absolute path before computing relative path
    reference_abs = reference.resolve()
    try:
        rel_reference = reference_abs.relative_to(output_dir)
    except ValueError:
        # Use relative path (possibly with ..) when outside output_dir
        rel_reference = os.path.relpath(reference_abs, output_dir)

    raw_output_rel = "circlemap_raw.bed"

    cmd = (
        f"{circle_map_path} Realign "
        f"-t {threads} "
        f"-i {rel_candidates} "
        f"-qbam {rel_qname} "
        f"-sbam {rel_sorted} "
        f"-fasta {rel_reference} "
        f"-o {raw_output_rel}"
    )
    if run_command(cmd, "Circle-Map Realign", cwd=output_dir) != 0:
        raise RuntimeError("Circle-Map Realign failed")
    return raw_output


def parse_circle_map_output(raw_output: Path, output_dir: Path) -> Path:
    """Convert raw Circle-Map output into standard BED format."""
    standard_bed = output_dir / "detected_microdna.bed"

    if not raw_output.exists():
        # No circular DNA detected; create an empty BED file
        logger.warning(f"Circle-Map did not generate output file {raw_output}; no circular DNA may have been detected")
        standard_bed.touch()
        return standard_bed

    count = 0
    with open(raw_output, "r") as fin, open(standard_bed, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("track"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                chrom, start, end = parts[0], int(parts[1]), int(parts[2])
            except ValueError:
                continue
            score = "1.0"
            name = f"circle_{count}"
            fout.write(f"{chrom}\t{start}\t{end}\t{name}\t{score}\n")
            count += 1
    logger.info(f"Standardized BED written to {standard_bed} ({count} records)")
    return standard_bed


def run_circlemmap(r1: Path, r2: Path, reference: Path, output_dir: Path, threads: int) -> Path:
    # 1. Align reads with BWA and generate qname- and coordinate-sorted BAMs
    qname_bam, sorted_bam = align_reads(r1, r2, reference, output_dir, threads)

    circle_map_path = find_circle_map()
    if not circle_map_path:
        raise RuntimeError("Circle-Map executable not found; install via: conda install -c bioconda circle-map")

    # 2. ReadExtractor (switch into output_dir and pass relative filenames)
    candidates_bam = run_circle_map_readextractor(qname_bam, output_dir, circle_map_path)

    # 3. Sort and index candidate BAM
    candidates_sorted_bam = sort_and_index_bam(candidates_bam, output_dir, threads)

    # 4. Realign (likewise using relative paths under output_dir)
    raw_bed = run_circle_map_realign(
        candidates_sorted_bam,
        qname_bam,
        sorted_bam,
        reference,
        output_dir,
        circle_map_path,
        threads,
    )

    # 5. Parse output
    standard_bed = parse_circle_map_output(raw_bed, output_dir)
    return standard_bed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Circle-Map eccDNA detection")
    parser.add_argument("--r1", required=True, type=Path)
    parser.add_argument("--r2", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    if not args.r1.exists() or not args.r2.exists():
        print("[ERROR] FASTQ file not found", file=sys.stderr)
        sys.exit(1)
    if not args.reference.exists():
        print("[ERROR] Reference genome not found", file=sys.stderr)
        sys.exit(1)

    try:
        bed = run_circlemmap(args.r1, args.r2, args.reference, args.output_dir, args.threads)
        print(f"[INFO] Detection completed, BED: {bed}")
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()