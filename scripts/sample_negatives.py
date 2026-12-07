#!/usr/bin/env python3
"""Sample gap-free background negative DNA sequences (otherDNA) from the reference genome.

Usage:
  python scripts/sample_negatives.py --ratio 1.2 --ref refs/hg19.fa
"""
import argparse
import random
import sys
from pathlib import Path
import numpy as np

# Ensure parent directory is on sys.path for direct script execution
sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import PROCESSED_DATA_DIR, HG19_FA, SEQUENCE_LENGTH, SAMTOOLS
from src.utils import setup_logger, ensure_faidx, read_fai, extract_regions

logger = setup_logger('sample_negatives')


def count_fasta_records(path: Path) -> int:
    """Count the number of FASTA entries in `path`."""
    if not path.exists():
        return 0
    count = 0
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('>'):
                count += 1
    return count


def is_valid_sequence(seq: str, target_len: int) -> bool:
    """Return True if `seq` has exact length `target_len` and contains only A/C/G/T."""
    if len(seq) != target_len:
        return False
    return set(seq).issubset({'A', 'C', 'G', 'T'})


def main():
    p = argparse.ArgumentParser(
        description="Randomly sample negative DNA sequences (otherDNA) from reference genome.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument('--count', type=int, default=100000, 
                   help="Number of negative sequences to sample when --ratio is not set")
    p.add_argument('--ratio', type=float, default=None, 
                   help="Target negative-to-positive ratio (negatives / positives); overrides --count")
    
    p.add_argument('--ecc-fasta', type=Path, default=PROCESSED_DATA_DIR / "eccDNA.fa",
                   help="Positive FASTA path used to count positive samples")
    p.add_argument('--other-fasta', type=Path, default=PROCESSED_DATA_DIR / "otherDNA.fa",
                   help="Negative FASTA path (existing records are counted and new samples appended)")
    p.add_argument('--ref', type=Path, default=HG19_FA,
                   help="Reference genome FASTA path")
    p.add_argument('--target-len', type=int, default=SEQUENCE_LENGTH,
                   help="Sampled sequence length (bp)")
    p.add_argument('--batch-size', type=int, default=50000,
                   help="Number of candidate intervals fetched per extraction batch")
    
    args = p.parse_args()

    pos_count = count_fasta_records(args.ecc_fasta)
    neg_count = count_fasta_records(args.other_fasta)
    
    logger.info(f"Current dataset statistics:")
    logger.info(f"  Positive (eccDNA)  : {pos_count}")
    logger.info(f"  Negative (otherDNA): {neg_count}")

    if args.ratio is not None:
        if pos_count == 0:
            logger.error("Positive dataset is empty or missing. Cannot use --ratio. Please process eccDNA first.")
            sys.exit(1)
        target_neg_count = int(pos_count * args.ratio)
        to_generate = target_neg_count - neg_count
        
        logger.info(f"Target ratio set to {args.ratio}.")
        logger.info(f"Target total negative count: {target_neg_count}")
        
        if to_generate <= 0:
            logger.info("Current negative samples meet or exceed the target ratio. No new samples needed.")
            sys.exit(0)
    else:
        to_generate = args.count

    logger.info(f"Task: Generate {to_generate} new negative samples.")

    ensure_faidx(args.ref, SAMTOOLS)
    fai = read_fai(args.ref)
    lengths = fai['lengths']
    
    if not lengths:
        logger.error(f"Failed to load reference index from {args.ref}.fai")
        sys.exit(1)

    # Filter out contigs too short for sampling
    valid_chroms = {}
    for chrom, length in lengths.items():
        if length > args.target_len * 2 and ("chr" in chrom or chrom.isalnum()):
            valid_chroms[chrom] = length

    chrom_names = list(valid_chroms.keys())
    # Weight chromosome sampling probabilities by length for uniform genome-wide coverage
    chrom_probs = np.array(list(valid_chroms.values()), dtype=np.float64)
    chrom_probs /= chrom_probs.sum()

    args.other_fasta.parent.mkdir(parents=True, exist_ok=True)
    
    generated = 0
    batch_index = 1
    
    with open(args.other_fasta, 'a', encoding='utf-8') as out_f:
        while generated < to_generate:
            remaining = to_generate - generated
            # Oversample by 20% to compensate for intervals discarded due to N bases
            current_batch_size = min(args.batch_size, int(remaining * 1.2))
            
            logger.info(f"Batch {batch_index}: Sampling {current_batch_size} candidate regions...")
            
            regions = []
            for _ in range(current_batch_size):
                chrom = np.random.choice(chrom_names, p=chrom_probs)
                # 1-based closed interval with exact target_len span
                start = random.randint(1, valid_chroms[chrom] - args.target_len)
                end = start + args.target_len - 1 
                regions.append((chrom, start, end))

            seq_map, skipped = extract_regions(args.ref, regions, SAMTOOLS)
            
            valid_count_in_batch = 0
            for chrom, start, end in regions:
                if generated >= to_generate:
                    break
                
                seq = seq_map.get((chrom, start, end), "").upper()
                
                if is_valid_sequence(seq, args.target_len):
                    header = f">random_neg_{generated}_{chrom}:{start}-{end}|otherDNA"
                    out_f.write(f"{header}\n")
                    for i in range(0, len(seq), 70):
                        out_f.write(seq[i:i+70] + "\n")
                    
                    generated += 1
                    valid_count_in_batch += 1
            
            logger.info(f"Batch {batch_index} done: Extracted {valid_count_in_batch} valid sequences. "
                        f"Progress: {generated}/{to_generate}")
            batch_index += 1

    logger.info("Successfully completed negative sample expansion.")
    logger.info(f"New negative samples added to: {args.other_fasta}")


if __name__ == "__main__":
    main()