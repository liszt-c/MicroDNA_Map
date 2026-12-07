#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_microdna.py
====================

Randomly sample genomic intervals from a reference genome, or load real
microDNA sequences from FASTA files, to generate simulated microDNA truth BED,
FASTA templates, and junction metadata.

Supported modes:
1. Random mode (default): randomly sample microDNA body regions from the reference genome.
2. Real-sequence mode: pass --input_fasta_dir pointing to a FASTA file or directory of
   .fa/.fasta files to use real microDNA sequences as circular bodies. If
   --background_chroms is specified, only sequences from those chromosomes are retained.

Template files:
- microdna_sequences.fa: linear context sequences with flanks (upstream + body + downstream)
- microdna_circular_templates.fa: pure circular body sequences strictly covering [start, end),
  ensuring the head-to-tail breakpoint aligns identically between Circle-seq, WGS
  simulations, and microdna_truth.bed.

Outputs:
- microdna_truth.bed
- microdna_sequences.fa
- microdna_circular_templates.fa
- junction_info.tsv

Usage:
    python benchmark/simulate/generate_microdna.py --genome_path refs/hg19.fa --num_sites 10000
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pysam

# Project path resolution
BENCHMARK_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_OUTPUT_DIR = BENCHMARK_DIR / "results" / "truth"
DEFAULT_CONFIG = BENCHMARK_DIR / "config.yaml"
DEFAULT_FLANK = 50
DEFAULT_NUM_SITES = 10000
DEFAULT_MIN_LEN = 200
DEFAULT_MAX_LEN = 800
DEFAULT_SEED = 42
N_MAX_FRACTION = 0.10


def load_yaml_config(config_path: Path) -> dict:
    if not config_path.exists():
        return {}
    try:
        import yaml
    except ImportError:
        print("[WARN] PyYAML is not installed; falling back to default parameters.", file=sys.stderr)
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        try:
            cfg = yaml.safe_load(f)
            return cfg if isinstance(cfg, dict) else {}
        except yaml.YAMLError as e:
            print(f"[WARN] Failed to parse config.yaml: {e}", file=sys.stderr)
            return {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate simulated microDNA.")
    parser.add_argument("--num_sites", type=int, default=None,
                        help="Number of microDNA sites to generate (default: from config or 10000)")
    parser.add_argument("--min_len", type=int, default=None,
                        help="Minimum microDNA body length (default: 200)")
    parser.add_argument("--max_len", type=int, default=None,
                        help="Maximum microDNA body length (default: 800)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed (default: 42)")
    parser.add_argument("--genome_path", type=str, default=None,
                        help="Path to hg19.fa reference genome")
    parser.add_argument("--gap_bed", type=str, default=None,
                        help="Optional gap BED file (e.g., UCSC gap.txt converted to BED). "
                             "If not provided, N-content filtering is used.")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory (default: benchmark/results/truth)")
    parser.add_argument("--flank", type=int, default=None,
                        help="Length of upstream/downstream flanking sequence for linear context (default: 50)")
    parser.add_argument("--input_fasta_dir", type=str, default=None,
                        help="Directory or File containing real microDNA FASTA sequences. "
                             "If provided, will use these sequences as microDNA bodies.")
    parser.add_argument("--background_chroms", type=str, default=None,
                        help="Comma-separated list of allowed chromosomes (e.g. chr21,chr22). "
                             "Crucial for preventing WGS alignment to non-background chromosomes.")
    return parser.parse_args()


def weighted_chromosome_choice(chroms: List[str], lengths: List[int]) -> Tuple[str, int]:
    total = sum(lengths)
    r = random.uniform(0, total)
    for chrom, length in zip(chroms, lengths):
        if r < length:
            return chrom, length
        r -= length
    return chroms[-1], lengths[-1]


def n_fraction(seq: str) -> float:
    if len(seq) == 0:
        return 1.0
    return (seq.count("N") + seq.count("n")) / len(seq)


def load_gap_regions(gap_bed: Optional[str]) -> Dict[str, List[Tuple[int, int]]]:
    gaps: Dict[str, List[Tuple[int, int]]] = {}
    if not gap_bed:
        return gaps
    gap_path = Path(gap_bed)
    if not gap_path.exists():
        print(f"[WARN] Gap BED file not found: {gap_path}", file=sys.stderr)
        return gaps
    with open(gap_path, "r") as f:
        for line in f:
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
            gaps.setdefault(chrom, []).append((start, end))
    return gaps


def overlaps_gap(chrom: str, start: int, end: int, gap_dict: Dict[str, List[Tuple[int, int]]]) -> bool:
    for g_start, g_end in gap_dict.get(chrom, []):
        if start < g_end and end > g_start:
            return True
    return False


def write_fasta_record(f, header: str, sequence: str, line_width: int = 80) -> None:
    f.write(f">{header}\n")
    for i in range(0, len(sequence), line_width):
        f.write(sequence[i:i + line_width] + "\n")


def parse_fasta_header(header: str) -> Optional[Tuple[str, int, int]]:
    """
    Robust FASTA header parser handling floating-point coordinates such as:
    >chr13:52514242.0-52514642.0
    """
    header = header.strip()
    if header.startswith(">"):
        header = header[1:]

    # Scan pipe-delimited segments directly for chrom:start-end
    for seg in header.split("|"):
        # Match: chrom:int(.0)-int(.0)
        match = re.search(r"([a-zA-Z0-9_]+):(\d+)(?:\.\d+)?-(\d+)(?:\.\d+)?", seg)
        if match:
            chrom = match.group(1).strip()
            start = int(match.group(2))
            end = int(match.group(3))

            if start >= 0 and end > start:
                return chrom, start, end
    return None


def read_real_microdna_fasta(input_path: Path, allowed_chroms: Optional[set] = None) -> List[Tuple[str, int, int, str]]:
    records = []

    # Support both directory and single-file inputs
    if input_path.is_dir():
        fa_files = list(input_path.glob("*.fa")) + list(input_path.glob("*.fasta"))
    else:
        fa_files = [input_path]

    for fa_file in fa_files:
        with open(fa_file, "r", encoding="utf-8") as f:
            current_header = None
            current_seq = []
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if current_header is not None:
                        seq = "".join(current_seq).upper()
                        loc = parse_fasta_header(current_header)
                        if loc is not None:
                            chrom, start, end = loc
                            if allowed_chroms is None or chrom in allowed_chroms:
                                records.append((chrom, start, end, seq))
                    current_header = line
                    current_seq = []
                else:
                    if current_header is None:
                        continue
                    current_seq.append(line)
            if current_header is not None:
                seq = "".join(current_seq).upper()
                loc = parse_fasta_header(current_header)
                if loc is not None:
                    chrom, start, end = loc
                    if allowed_chroms is None or chrom in allowed_chroms:
                        records.append((chrom, start, end, seq))
    return records


def generate_from_real_fasta(
    fasta: pysam.FastaFile,
    records: List[Tuple[str, int, int, str]],
    num_sites: int,
    flank: int,
    output_dir: Path,
    seed: int,
    gap_dict: Dict[str, List[Tuple[int, int]]],
) -> None:
    random.seed(seed)

    if len(records) > num_sites:
        selected = random.sample(records, num_sites)
    else:
        selected = records
        print(f"[WARN] Eligible real microDNA records ({len(records)}) fewer than requested ({num_sites}); using all records.")

    truth_bed = output_dir / "microdna_truth.bed"
    truth_fasta = output_dir / "microdna_sequences.fa"
    circular_fasta = output_dir / "microdna_circular_templates.fa"
    junction_tsv = output_dir / "junction_info.tsv"

    with open(truth_bed, "w") as bed_f, \
         open(truth_fasta, "w") as lin_fa, \
         open(circular_fasta, "w") as cir_fa, \
         open(junction_tsv, "w") as junc_f:

        junc_f.write("id\tchr\tjunction_pos\tbody_start\tbody_end\n")

        for idx, (chrom, orig_start, orig_end, body_seq) in enumerate(selected):
            body_len = len(body_seq)
            start = orig_start
            end = start + body_len

            if body_len <= 0:
                continue

            if gap_dict and overlaps_gap(chrom, start, end, gap_dict):
                continue

            try:
                upstream = fasta.fetch(chrom, max(0, start - flank), start).upper()
            except Exception:
                upstream = ""
            try:
                downstream = fasta.fetch(chrom, end, min(end + flank, fasta.get_reference_length(chrom))).upper()
            except Exception:
                downstream = ""

            if len(upstream) < flank:
                upstream = "N" * (flank - len(upstream)) + upstream
            if len(downstream) < flank:
                downstream = downstream + "N" * (flank - len(downstream))

            linear_seq = upstream + body_seq + downstream
            # Circular template uses only the pure body so the head-to-tail breakpoint aligns with [start, end)
            circular_seq = body_seq

            micro_id = f"microdna_{idx}"

            bed_f.write(f"{chrom}\t{start}\t{end}\t{body_len}\t{micro_id}\n")
            write_fasta_record(lin_fa, f"{micro_id} chrom={chrom} start={start} end={end} length={body_len}", linear_seq)
            write_fasta_record(cir_fa, f"{micro_id} chrom={chrom} start={start} end={end} length={body_len}", circular_seq)
            junc_f.write(f"{micro_id}\t{chrom}\t{start}\t{start}\t{end}\n")

            if (idx + 1) % 100 == 0:
                print(f"[INFO] Processed {idx + 1}/{len(selected)} real sequences")


def generate_random(
    fasta: pysam.FastaFile,
    chroms: List[str],
    lengths: List[int],
    num_sites: int,
    min_len: int,
    max_len: int,
    flank: int,
    seed: int,
    gap_dict: Dict[str, List[Tuple[int, int]]],
    output_dir: Path,
) -> None:
    random.seed(seed)

    truth_bed = output_dir / "microdna_truth.bed"
    truth_fasta = output_dir / "microdna_sequences.fa"
    circular_fasta = output_dir / "microdna_circular_templates.fa"
    junction_tsv = output_dir / "junction_info.tsv"

    used_sites = set()
    with open(truth_bed, "w") as bed_f, \
         open(truth_fasta, "w") as lin_fa, \
         open(circular_fasta, "w") as cir_fa, \
         open(junction_tsv, "w") as junc_f:

        junc_f.write("id\tchr\tjunction_pos\tbody_start\tbody_end\n")
        site_idx = 0
        attempts_per_site = 5000

        while site_idx < num_sites:
            success = False
            for _ in range(attempts_per_site):
                chrom, chrom_len = weighted_chromosome_choice(chroms, lengths)
                body_len = random.randint(min_len, max_len)
                max_start = chrom_len - flank - body_len
                if max_start < flank:
                    continue
                start = random.randint(flank, max_start)
                end = start + body_len
                if (chrom, start, end) in used_sites:
                    continue
                if gap_dict and overlaps_gap(chrom, start - flank, end + flank, gap_dict):
                    continue

                try:
                    upstream = fasta.fetch(chrom, start - flank, start).upper()
                    body = fasta.fetch(chrom, start, end).upper()
                    downstream = fasta.fetch(chrom, end, end + flank).upper()
                except Exception:
                    continue

                if n_fraction(upstream) > N_MAX_FRACTION or \
                   n_fraction(body) > N_MAX_FRACTION or \
                   n_fraction(downstream) > N_MAX_FRACTION:
                    continue

                used_sites.add((chrom, start, end))
                linear_seq = upstream + body + downstream
                # Circular template uses only the pure body so the head-to-tail breakpoint aligns with [start, end)
                circular_seq = body
                micro_id = f"microdna_{site_idx}"

                bed_f.write(f"{chrom}\t{start}\t{end}\t{body_len}\t{micro_id}\n")
                write_fasta_record(lin_fa, f"{micro_id} chrom={chrom} start={start} end={end} length={body_len}", linear_seq)
                write_fasta_record(cir_fa, f"{micro_id} chrom={chrom} start={start} end={end} length={body_len}", circular_seq)
                junc_f.write(f"{micro_id}\t{chrom}\t{start}\t{start}\t{end}\n")

                if (site_idx + 1) % 100 == 0:
                    print(f"[INFO] Generated {site_idx + 1}/{num_sites}")
                site_idx += 1
                success = True
                break

            if not success:
                print(f"[ERROR] Failed to generate site {site_idx}.", file=sys.stderr)
                sys.exit(1)


def main() -> None:
    args = parse_args()
    config = load_yaml_config(DEFAULT_CONFIG)

    genome_cfg = config.get("genome", {})
    sim_cfg = config.get("simulation", {})
    experiment_cfg = config.get("experiment", {})

    genome_path = args.genome_path or genome_cfg.get("reference")
    gap_bed = args.gap_bed or genome_cfg.get("gap_bed")
    num_sites = args.num_sites if args.num_sites is not None else sim_cfg.get("num_sites", DEFAULT_NUM_SITES)
    min_len = args.min_len if args.min_len is not None else sim_cfg.get("min_length", DEFAULT_MIN_LEN)
    max_len = args.max_len if args.max_len is not None else sim_cfg.get("max_length", DEFAULT_MAX_LEN)
    seed = args.seed if args.seed is not None else experiment_cfg.get("seed", DEFAULT_SEED)
    flank = args.flank if args.flank is not None else sim_cfg.get("flank", DEFAULT_FLANK)

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        if "output_dir" in experiment_cfg:
            output_dir = Path(experiment_cfg["output_dir"]) / "truth"
        else:
            output_dir = DEFAULT_OUTPUT_DIR

    if not genome_path:
        print("[ERROR] Reference genome path not provided.", file=sys.stderr)
        sys.exit(1)
    genome_path = Path(genome_path)
    if not genome_path.exists():
        print(f"[ERROR] Reference genome file not found: {genome_path}", file=sys.stderr)
        sys.exit(1)

    if min_len <= 0 or max_len < min_len:
        print("[ERROR] Invalid length parameters.", file=sys.stderr)
        sys.exit(1)
    if flank < 0:
        print("[ERROR] flank cannot be negative.", file=sys.stderr)
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        fasta = pysam.FastaFile(str(genome_path))
    except Exception as e:
        print(f"[ERROR] Failed to open reference genome: {e}", file=sys.stderr)
        sys.exit(1)

    gap_dict = load_gap_regions(gap_bed)

    # Determine allowed chromosomes
    allowed_chroms = None
    if args.background_chroms:
        allowed_chroms = set(c.strip() for c in args.background_chroms.split(",") if c.strip())
        print(f"[INFO] Restricting microDNA extraction to chromosomes: {allowed_chroms}")

    if args.input_fasta_dir:
        input_path = Path(args.input_fasta_dir)
        if not input_path.exists():
            print(f"[ERROR] Specified real FASTA input not found: {input_path}", file=sys.stderr)
            sys.exit(1)
        print(f"[INFO] Reading sequences from real microDNA FASTA: {input_path}")
        records = read_real_microdna_fasta(input_path, allowed_chroms)
        print(f"[INFO] Loaded {len(records)} usable real sequences")
        if len(records) == 0:
            print("[ERROR] No valid sequences loaded. In quick mode, ensure the input data includes sequences from background chromosomes.", file=sys.stderr)
            sys.exit(1)

        generate_from_real_fasta(
            fasta=fasta,
            records=records,
            num_sites=num_sites,
            flank=flank,
            output_dir=output_dir,
            seed=seed,
            gap_dict=gap_dict,
        )
    else:
        print("[INFO] Random mode: sampling microDNA loci from reference genome")
        # Use background_chroms if supplied; otherwise standard nuclear chromosomes
        if allowed_chroms:
            chroms = [c for c in fasta.references if c in allowed_chroms]
        else:
            default_chroms = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
            chroms = [c for c in fasta.references if c in default_chroms]

        if not chroms:
            print("[ERROR] No matching target chromosomes found in reference genome.", file=sys.stderr)
            sys.exit(1)
        lengths = [fasta.get_reference_length(c) for c in chroms]

        generate_random(
            fasta=fasta,
            chroms=chroms,
            lengths=lengths,
            num_sites=num_sites,
            min_len=min_len,
            max_len=max_len,
            flank=flank,
            seed=seed,
            gap_dict=gap_dict,
            output_dir=output_dir,
        )

    fasta.close()
    print("[INFO] Simulated microDNA generation completed.")


if __name__ == "__main__":
    main()