#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
simulate_circseq.py
===================

Simulate paired-end sequencing reads from a Circle-seq enrichment experiment.
Supports parallel generation across multiple copy-number levels.

Core modeling features:
1. Uses the pure microDNA body as a closed circular template (head-to-tail breakpoint
   strictly aligned to microdna_truth.bed) and supports arbitrary circular wrap-around
   slicing to model random fragmentation of RCA concatemers.
2. Uses uniform random fragmentation around the full circle by default
   (junction_enrichment_factor = 0.0), avoiding artificial breakpoint sampling bias.
3. Supports mixing in residual linear genomic background reads at a specified ratio
   (default linear_background_ratio = 0.05, i.e., 5% of total reads), sampled as
   gap-free (no N bases) paired-end fragments from background chromosomes with the
   same sequencing error rate.
4. Keeps uniform per-copy circular coverage (coverage_per_copy = 3 -> 3x/15x/30x/150x)
   to establish a controlled theoretical Limit of Detection (LOD) baseline.

Usage:
    python benchmark/simulate/simulate_circseq.py --copy_numbers 1,5,10,50 --genome_path refs/hg19.fa
"""

from __future__ import annotations

import argparse
import math
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

import pysam

BENCHMARK_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TRUTH_DIR = BENCHMARK_DIR / "results" / "truth"
DEFAULT_OUTPUT_DIR = BENCHMARK_DIR / "results" / "circseq"

DEFAULT_COPY_NUMBERS = "1,5,10,50"
DEFAULT_READ_LENGTH = 150
DEFAULT_INSERT_SIZE_MEAN = 300
DEFAULT_INSERT_SIZE_STD = 50
DEFAULT_COVERAGE_PER_COPY = 3.0
DEFAULT_JUNCTION_ENRICHMENT = 0.0
DEFAULT_LINEAR_BG_RATIO = 0.05
DEFAULT_BG_CHROMS = "chr1,chr2,chr3,chr4,chr5"
DEFAULT_ERROR_RATE = 0.001
DEFAULT_SEED = 42
DEFAULT_THREADS = 8
JUNCTION_WINDOW = 200
BG_SEED_OFFSET = 200000

_COMP_TABLE = str.maketrans("ACGTacgt", "TGCAtgca")
_ALT_BASES = {
    "A": ("C", "G", "T"),
    "C": ("A", "G", "T"),
    "G": ("A", "C", "T"),
    "T": ("A", "C", "G"),
}


def parse_fasta(file_path: Path) -> Dict[str, str]:
    sequences: Dict[str, str] = {}
    current_id = None
    current_seq: List[str] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    sequences[current_id] = "".join(current_seq).upper()
                current_id = line[1:].split()[0]
                current_seq = []
            else:
                if current_id is None:
                    raise ValueError("Invalid FASTA format")
                current_seq.append(line)
    if current_id is not None:
        sequences[current_id] = "".join(current_seq).upper()
    return sequences


def parse_junction_info(tsv_path: Path) -> Dict[str, Dict[str, int]]:
    info = {}
    with open(tsv_path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split("\t")
        if header[:1] != ["id"]:
            raise ValueError("Invalid junction_info.tsv header")
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 5:
                continue
            micro_id, chrom, jpos, bstart, bend = parts
            info[micro_id] = {
                "chrom": chrom,
                "junction_pos": int(jpos),
                "body_start": int(bstart),
                "body_end": int(bend),
            }
    return info


def reverse_complement(seq: str) -> str:
    return seq.translate(_COMP_TABLE)[::-1]


def circular_slice(seq: str, start: int, length: int) -> str:
    """Extract a circular slice with arbitrary wrap-around (modelling random fragmentation of RCA concatemers)."""
    circ_len = len(seq)
    start = start % circ_len
    if start + length <= circ_len:
        return seq[start:start + length]
    repeats = (start + length) // circ_len + 1
    return (seq * repeats)[start:start + length]


def introduce_errors(seq: str, error_rate: float, rng: random.Random) -> str:
    """
    Simulate independent per-base Bernoulli(error_rate) substitutions via exact geometric skipping.
    Mathematically equivalent to per-base sampling while avoiding per-base RNG calls.
    """
    if error_rate <= 0.0:
        return seq
    if error_rate >= 1.0:
        return "".join(_ALT_BASES.get(c.upper(), ("A", "C", "G", "T"))[rng.randrange(3)] for c in seq)

    n = len(seq)
    log_1_minus_p = math.log(1.0 - error_rate)
    u = rng.random()
    pos = int(math.log(1.0 - u) / log_1_minus_p) if u > 0.0 else 0
    if pos >= n:
        return seq

    new_seq = list(seq)
    while pos < n:
        base = new_seq[pos].upper()
        choices = _ALT_BASES.get(base, ("A", "C", "G", "T"))
        new_seq[pos] = choices[rng.randrange(len(choices))]
        u = rng.random()
        step = int(math.log(1.0 - u) / log_1_minus_p) if u > 0.0 else 0
        pos += 1 + step
    return "".join(new_seq)


def write_fastq_record(f, name: str, seq: str, qual: str) -> None:
    f.write(f"@{name}\n{seq}\n+\n{qual}\n")


def extract_pure_body_template(
    micro_id: str,
    body_len: int,
    circular_sequences: Dict[str, str],
    linear_sequences: Dict[str, str],
) -> Optional[str]:
    """
    Retrieve the pure body circular template for [body_start, body_end) without +/-50 bp flanks:
    1. Prefer microdna_circular_templates.fa, verifying len == body_len to avoid stale flanked templates.
    2. Otherwise strip symmetric flanks from microdna_sequences.fa (upstream + body + downstream).
    """
    if micro_id in circular_sequences:
        cseq = circular_sequences[micro_id]
        if len(cseq) == body_len:
            return cseq

    if micro_id in linear_sequences:
        lseq = linear_sequences[micro_id]
        if len(lseq) == body_len:
            return lseq
        if len(lseq) > body_len and (len(lseq) - body_len) % 2 == 0:
            flank = (len(lseq) - body_len) // 2
            return lseq[flank:flank + body_len]

    return None


def choose_chrom_weighted(chrom_lengths: Dict[str, int], rng: random.Random) -> str:
    total = sum(chrom_lengths.values())
    r = rng.uniform(0, total)
    for chrom, length in chrom_lengths.items():
        if r < length:
            return chrom
        r -= length
    return list(chrom_lengths.keys())[-1]


def generate_linear_background_reads(
    genome_path: Path,
    background_chroms: List[str],
    num_pairs: int,
    read_length: int,
    insert_size_mean: int,
    insert_size_std: int,
    error_rate: float,
    copy_number: int,
    rng: random.Random,
    r1_f,
    r2_f,
) -> int:
    """Sample gap-free residual linear genomic DNA paired-end reads from specified background chromosomes."""
    if num_pairs <= 0:
        return 0

    fasta = pysam.FastaFile(str(genome_path))
    try:
        ref_set = set(fasta.references)
        chrom_lengths: Dict[str, int] = {}
        for chrom in background_chroms:
            if chrom in ref_set:
                c_len = fasta.get_reference_length(chrom)
                if c_len > read_length * 2:
                    chrom_lengths[chrom] = c_len

        if not chrom_lengths:
            raise RuntimeError(f"No valid background chromosomes found in reference genome: {background_chroms}")

        qual = "I" * read_length
        generated = 0
        attempts = 0
        max_attempts = max(num_pairs * 20, 1000)

        while generated < num_pairs and attempts < max_attempts:
            attempts += 1
            chrom = choose_chrom_weighted(chrom_lengths, rng)
            c_len = chrom_lengths[chrom]

            insert_size = int(rng.gauss(insert_size_mean, insert_size_std))
            insert_size = max(insert_size, read_length)
            max_start = c_len - insert_size
            if max_start <= 0:
                continue

            frag_start = rng.randint(0, max_start)
            frag_end = frag_start + insert_size

            try:
                frag_seq = fasta.fetch(chrom, frag_start, frag_end).upper()
            except Exception:
                continue

            # Skip unassembled centromeric/telomeric regions containing N bases so linear background remains mappable
            if len(frag_seq) < read_length or "N" in frag_seq:
                continue

            r1_seq = introduce_errors(frag_seq[:read_length], error_rate, rng)
            r2_template = frag_seq[-read_length:]
            r2_seq = introduce_errors(reverse_complement(r2_template), error_rate, rng)

            read_name = f"linearbg_{chrom}_{frag_start}_cn{copy_number}_pair{generated}"
            write_fastq_record(r1_f, read_name, r1_seq, qual)
            write_fastq_record(r2_f, read_name, r2_seq, qual)
            generated += 1

        return generated
    finally:
        fasta.close()


def simulate_one_copy_number(
    copy_number: int,
    micro_ids: List[str],
    circular_sequences: Dict[str, str],
    linear_sequences: Dict[str, str],
    junction_info: Dict[str, Dict[str, int]],
    output_dir: Path,
    read_length: int,
    insert_size_mean: int,
    insert_size_std: int,
    coverage_per_copy: float,
    junction_enrichment: float,
    error_rate: float,
    seed: int,
    genome_path: Optional[Path] = None,
    background_chroms: Optional[List[str]] = None,
    linear_background_ratio: float = DEFAULT_LINEAR_BG_RATIO,
) -> None:
    cn_dir = output_dir / f"cn{copy_number}"
    cn_dir.mkdir(parents=True, exist_ok=True)
    r1_path = cn_dir / "circseq_R1.fastq"
    r2_path = cn_dir / "circseq_R2.fastq"

    rng = random.Random(seed + copy_number)
    qual = "I" * read_length
    target_cov = copy_number * coverage_per_copy
    print(
        f"[INFO] Generating Circle-seq data for copy number {copy_number} "
        f"(circular depth={target_cov:g}x, junction enrichment={junction_enrichment}, linear background ratio={linear_background_ratio:.1%})..."
    )

    with open(r1_path, "w", encoding="utf-8") as r1_f, open(r2_path, "w", encoding="utf-8") as r2_f:
        circ_pairs = 0
        for idx, micro_id in enumerate(micro_ids):
            if micro_id not in junction_info:
                continue
            info = junction_info[micro_id]
            body_len = info["body_end"] - info["body_start"]
            if body_len <= 0:
                continue

            circular_seq = extract_pure_body_template(
                micro_id, body_len, circular_sequences, linear_sequences
            )
            if not circular_seq:
                continue

            circ_len = len(circular_seq)
            if circ_len < read_length:
                continue

            pairs = max(1, int(round(target_cov * circ_len / (2 * read_length))))
            # Head-to-tail breakpoint of the pure body circular template lies at index 0 (circ_len -> 0)
            win_start = -JUNCTION_WINDOW
            win_end = JUNCTION_WINDOW

            for pair_idx in range(pairs):
                if junction_enrichment > 0.0 and rng.random() < junction_enrichment:
                    s = rng.randint(win_start, win_end - 1) % circ_len
                else:
                    s = rng.randint(0, circ_len - 1)

                insert_size = int(rng.gauss(insert_size_mean, insert_size_std))
                insert_size = max(insert_size, read_length)

                r1_seq = circular_slice(circular_seq, s, read_length)
                mate_start = s + insert_size - read_length
                r2_template = circular_slice(circular_seq, mate_start, read_length)
                r2_seq = reverse_complement(r2_template)

                r1_seq = introduce_errors(r1_seq, error_rate, rng)
                r2_seq = introduce_errors(r2_seq, error_rate, rng)

                read_name = f"{micro_id}_cn{copy_number}_pair{pair_idx}"
                write_fastq_record(r1_f, read_name, r1_seq, qual)
                write_fastq_record(r2_f, read_name, r2_seq, qual)
                circ_pairs += 1

            if (idx + 1) % 1000 == 0:
                print(f"[INFO] [cn{copy_number}] Processed {idx + 1}/{len(micro_ids)} microDNAs, total {circ_pairs} pairs")

        bg_pairs = 0
        if linear_background_ratio > 0.0 and circ_pairs > 0:
            if genome_path is None or not genome_path.exists():
                raise FileNotFoundError(
                    f"Linear background mixing is enabled (linear_background_ratio={linear_background_ratio}), but no valid --genome_path was provided."
                )
            bg_target = max(1, int(round(circ_pairs * linear_background_ratio / (1.0 - linear_background_ratio))))
            bg_rng = random.Random(seed + BG_SEED_OFFSET + copy_number)
            chrom_list = background_chroms if background_chroms else [
                c.strip() for c in DEFAULT_BG_CHROMS.split(",") if c.strip()
            ]
            bg_pairs = generate_linear_background_reads(
                genome_path=genome_path,
                background_chroms=chrom_list,
                num_pairs=bg_target,
                read_length=read_length,
                insert_size_mean=insert_size_mean,
                insert_size_std=insert_size_std,
                error_rate=error_rate,
                copy_number=copy_number,
                rng=bg_rng,
                r1_f=r1_f,
                r2_f=r2_f,
            )

        total_pairs = circ_pairs + bg_pairs
        actual_bg_pct = (bg_pairs / total_pairs * 100.0) if total_pairs > 0 else 0.0
        print(
            f"[INFO] Copy number {copy_number} completed: {circ_pairs} circular pairs + {bg_pairs} background pairs "
            f"= {total_pairs} total pairs (actual linear background {actual_bg_pct:.2f}%)"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate Circle-seq paired-end data")
    parser.add_argument("--truth_dir", type=str, default=str(DEFAULT_TRUTH_DIR))
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--copy_numbers", type=str, default=DEFAULT_COPY_NUMBERS)
    parser.add_argument("--read_length", type=int, default=DEFAULT_READ_LENGTH)
    parser.add_argument("--insert_size_mean", type=int, default=DEFAULT_INSERT_SIZE_MEAN)
    parser.add_argument("--insert_size_std", type=int, default=DEFAULT_INSERT_SIZE_STD)
    parser.add_argument("--coverage_per_copy", type=float, default=DEFAULT_COVERAGE_PER_COPY,
                        help="Base coverage per copy (default: 3.0, yielding 3x/15x/30x/150x for CN 1/5/10/50)")
    parser.add_argument("--junction_enrichment_factor", type=float, default=DEFAULT_JUNCTION_ENRICHMENT,
                        help="Extra enrichment ratio near breakpoints (default: 0.0 for uniform random fragmentation)")
    parser.add_argument("--linear_background_ratio", type=float, default=DEFAULT_LINEAR_BG_RATIO,
                        help="Fraction of residual linear genomic background reads in the library (default: 0.05, i.e., 5%%)")
    parser.add_argument("--genome_path", type=str, default=None,
                        help="Path to reference genome FASTA (required when linear_background_ratio > 0)")
    parser.add_argument("--background_chroms", type=str, default=DEFAULT_BG_CHROMS,
                        help="Comma-separated chromosomes for linear background sampling (default: chr1,chr2,chr3,chr4,chr5)")
    parser.add_argument("--error_rate", type=float, default=DEFAULT_ERROR_RATE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS,
                        help="Number of worker processes across copy numbers (default: 8)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    truth_dir = Path(args.truth_dir)
    output_dir = Path(args.output_dir)

    if not (0.0 <= args.linear_background_ratio < 1.0):
        print("[ERROR] linear_background_ratio must lie within [0.0, 1.0)", file=sys.stderr)
        sys.exit(1)

    if not (0.0 <= args.junction_enrichment_factor <= 1.0):
        print("[ERROR] junction_enrichment_factor must lie within [0.0, 1.0]", file=sys.stderr)
        sys.exit(1)

    copy_numbers = [int(x) for x in args.copy_numbers.split(",") if x.strip()]
    if not copy_numbers:
        print("[ERROR] No copy numbers provided", file=sys.stderr)
        sys.exit(1)

    genome_path: Optional[Path] = Path(args.genome_path) if args.genome_path else None
    if args.linear_background_ratio > 0.0:
        if genome_path is None or not genome_path.exists():
            print(f"[ERROR] linear_background_ratio > 0 requires a valid reference genome: {genome_path}", file=sys.stderr)
            sys.exit(1)
        if not (genome_path.parent / (genome_path.name + ".fai")).exists():
            print("[INFO] Building reference genome faidx index...")
            subprocess.run(["samtools", "faidx", str(genome_path)], check=True)

    bg_chroms = [c.strip() for c in args.background_chroms.split(",") if c.strip()]

    circ_fasta_path = truth_dir / "microdna_circular_templates.fa"
    lin_fasta_path = truth_dir / "microdna_sequences.fa"
    junc_path = truth_dir / "junction_info.tsv"

    if not junc_path.exists() or (not circ_fasta_path.exists() and not lin_fasta_path.exists()):
        print("[ERROR] Missing required input files (junction_info.tsv or microDNA template FASTA)", file=sys.stderr)
        sys.exit(1)

    circular_sequences = parse_fasta(circ_fasta_path) if circ_fasta_path.exists() else {}
    linear_sequences = parse_fasta(lin_fasta_path) if lin_fasta_path.exists() else {}
    junction_info = parse_junction_info(junc_path)

    if not junction_info or (not circular_sequences and not linear_sequences):
        print("[ERROR] Input files are empty or malformed", file=sys.stderr)
        sys.exit(1)

    micro_ids = list(junction_info.keys())
    print(f"[INFO] Loaded {len(micro_ids)} microDNAs")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Process different copy numbers in parallel
    max_workers = min(args.threads, len(copy_numbers))
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for cn in copy_numbers:
            future = executor.submit(
                simulate_one_copy_number,
                cn,
                micro_ids,
                circular_sequences,
                linear_sequences,
                junction_info,
                output_dir,
                args.read_length,
                args.insert_size_mean,
                args.insert_size_std,
                args.coverage_per_copy,
                args.junction_enrichment_factor,
                args.error_rate,
                args.seed,
                genome_path,
                bg_chroms,
                args.linear_background_ratio,
            )
            futures.append(future)
        for future in as_completed(futures):
            future.result()

    print("[INFO] All copy-number simulations completed")


if __name__ == "__main__":
    main()