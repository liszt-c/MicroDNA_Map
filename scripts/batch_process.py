"""End-to-end paired-end FASTQ screening pipeline for candidate microDNA loci.

Usage:
  python scripts/batch_process.py --input-dir data/raw --model models/cv --threads 16 --cleanup --keep-bam
"""
import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

# Ensure project root is on sys.path for direct script execution
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch
from tqdm import tqdm

from config import (
    CNVKIT_TEMP_DIR,
    DEFAULT_MICRO_CLUSTER_MAX_LEN,
    DEFAULT_MICRO_FOLD_CHANGE,
    DEFAULT_MICRO_MAX_LEN,
    DEFAULT_MICRO_MIN_LEN,
    DEFAULT_MICRO_WINDOW_SIZE,
    MICRO_COVERAGE_TEMP_DIR,
    MODEL_DIR,
    PREDICTIONS_DIR,
    RAW_DATA_DIR,
)
from src.pipeline import get_pipeline
from src.utils import CohortTimer, StageTimer, iter_fasta_file, setup_logger, configure_cpu_threads

_predict_module = None


def _get_predict_funcs():
    global _predict_module
    if _predict_module is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "predict", str(Path(__file__).resolve().parent / "predict.py")
        )
        _predict_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_predict_module)
    return _predict_module.load_model, _predict_module.predict_long_batched_stream, _predict_module.predict_long_single


logger = setup_logger("batch_process")


def find_fastq_pairs(directory: Path):
    """Discover paired-end FASTQ files matching _1/_2 or R1/R2 naming conventions."""
    pairs = []
    seen_bases = set()

    for pattern in ["*_1.fastq", "*_1.fq", "*_R1.fastq", "*_R1.fq"]:
        for r1 in sorted(directory.glob(pattern)):
            name = r1.name
            for suffix in ["_1.fastq", "_1.fq", "_R1.fastq", "_R1.fq"]:
                if name.endswith(suffix):
                    base = name[:-len(suffix)]
                    break
            else:
                continue

            if base in seen_bases:
                continue
            seen_bases.add(base)

            r2_candidates = [
                directory / f"{base}_2.fastq",
                directory / f"{base}_2.fq",
                directory / f"{base}_R2.fastq",
                directory / f"{base}_R2.fq",
            ]
            r2 = next((c for c in r2_candidates if c.exists()), None)
            if r2:
                pairs.append((base, r1, r2))
            else:
                logger.warning(f"Missing R2 pair for {r1.name}")

    return pairs


def parse_call_cns_params(call_cns_file: Path) -> Dict[str, str]:
    """Parse the parameter fingerprint header from the first line of a .call.cns file."""
    params = {}
    try:
        with open(call_cns_file, "r", encoding="utf-8") as f:
            first_line = f.readline().strip()
            if first_line.startswith("# params:"):
                raw_str = first_line.replace("# params:", "").strip()
                for item in raw_str.split(","):
                    if "=" in item:
                        k, v = item.split("=", 1)
                        params[k.strip()] = v.strip()
    except Exception:
        pass
    return params


def can_reuse_call_cns(call_cns_file: Path, expected_params: Dict[str, str]) -> Tuple[bool, str]:
    """Check whether an existing .call.cns file matches the active pipeline parameters."""
    if not call_cns_file.exists() or call_cns_file.stat().st_size == 0:
        return False, "File does not exist or is empty"

    cached_params = parse_call_cns_params(call_cns_file)
    if not cached_params:
        return False, "No parameter fingerprint found in existing file"

    for k, v in expected_params.items():
        if k not in cached_params:
            return False, f"Missing parameter '{k}' in cached file"
        if cached_params[k] != v:
            return False, f"Parameter mismatch: '{k}' (cached={cached_params[k]} vs current={v})"

    return True, "Parameters match"


def main():
    p = argparse.ArgumentParser(
        description="Batch process FASTQ -> MicroDNA",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input-dir", default=str(RAW_DATA_DIR), help="Directory containing paired-end FASTQ files")
    p.add_argument(
        "--pipeline",
        choices=["micro_coverage", "cnvkit"],
        default="micro_coverage",
        help="Pre-screening backend: 'micro_coverage' (MicroScan, default) or 'cnvkit' (macro-scale CNV)",
    )
    p.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    p.add_argument("--limit", type=float, default=0.75, help="Discriminator classification probability threshold")
    p.add_argument("--min-log2", type=float, default=None, help="Minimum log2 enrichment filter for pre-screened intervals")
    p.add_argument("--min-cnv-size", type=int, default=0, help="Minimum candidate interval length (bp)")
    p.add_argument("--max-cnv-size", type=int, default=None, help="Maximum candidate interval length (bp)")
    p.add_argument("--batch-size", type=int, default=None, help="Sliding-window inference batch size (adaptive default: GPU=1024, CPU=256)")
    p.add_argument("--min-region-len", type=int, default=150, help="Minimum retained predicted microDNA length (bp)")
    p.add_argument("--cleanup", action="store_true", help="Remove intermediate alignment and candidate FASTA files (retains call.cns)")
    p.add_argument("--keep-bam", action="store_true", help="Keep coordinate-sorted BAM and .bai files when --cleanup is set")
    p.add_argument("--force-align", action="store_true", help="Force BWA-MEM re-alignment even if a valid BAM already exists")
    p.add_argument("--force-call", action="store_true", help="Force re-running coverage pre-screening regardless of cached parameters")
    p.add_argument("--model", default=None, help="Path to model checkpoint (.pth) or CV directory")
    p.add_argument("--output-dir", default=str(PREDICTIONS_DIR), help="Output directory for BED, FASTA, and timing summaries")

    # MicroScan pre-scanning parameters
    p.add_argument("--window-size", type=int, default=DEFAULT_MICRO_WINDOW_SIZE, help="MicroScan micro-window size (bp)")
    p.add_argument("--fold-change", type=float, default=DEFAULT_MICRO_FOLD_CHANGE, help="MicroScan local enrichment fold-change threshold")
    p.add_argument("--cluster-max-len", type=int, default=DEFAULT_MICRO_CLUSTER_MAX_LEN, help="Maximum stitched candidate cluster span (bp)")

    args = p.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs = find_fastq_pairs(input_dir)
    if not pairs:
        logger.error(f"No paired FASTQ files found in {input_dir}")
        sys.exit(1)
    logger.info(f"Found {len(pairs)} sample pair(s). Active pipeline: '{args.pipeline}'.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        configure_cpu_threads(args.threads, logger=logger)

    batch_size = args.batch_size
    if batch_size is None or batch_size <= 0:
        batch_size = 1024 if device.type == "cuda" else 256

    model_path = Path(args.model) if args.model else MODEL_DIR / "best_model.pth"
    load_model_fn, predict_long_stream_fn, predict_long_fn = _get_predict_funcs()
    model, ecc_class_index = load_model_fn(model_path, device)

    temp_dir = MICRO_COVERAGE_TEMP_DIR if args.pipeline == "micro_coverage" else CNVKIT_TEMP_DIR
    pipeline_kwargs = {}
    if args.pipeline == "micro_coverage":
        pipeline_kwargs = {
            "window_size": args.window_size,
            "fold_change": args.fold_change,
            "min_region_len": DEFAULT_MICRO_MIN_LEN,
            "max_region_len": DEFAULT_MICRO_MAX_LEN,
            "cluster_max_len": args.cluster_max_len,
        }

    pipeline = get_pipeline(args.pipeline, output_dir=temp_dir, **pipeline_kwargs)
    cohort_timer = CohortTimer(title="COHORT EXECUTION TIMING SUMMARY (WGS Pipeline)")

    for base, r1, r2 in pairs:
        logger.info(f"\n{'='*60}\nProcessing sample: {base} [Pipeline: {args.pipeline}]\n{'='*60}")
        sample_timer = StageTimer(name=base, title=f"Sample: {base} (MicroDNA Map WGS Pipeline)")
        try:
            call_cns_file = temp_dir / f"{base}.call.cns"
            should_run_call = True

            if not args.force_call and args.pipeline == "micro_coverage":
                expected_params = pipeline.get_parameter_dict()
                can_reuse, reason = can_reuse_call_cns(call_cns_file, expected_params)
                if can_reuse:
                    logger.info(f"[{base}] Reusing existing '{call_cns_file.name}' (Parameters match current setting).")
                    call_cns = call_cns_file
                    should_run_call = False
                else:
                    logger.info(f"[{base}] Will re-run coverage profiling. Reason: {reason}.")

            if should_run_call:
                with sample_timer.track("1. Read Alignment & Sorting (BWA-MEM)", note=f"threads={args.threads}"):
                    bam_file = pipeline.align(
                        r1, r2, base, threads=args.threads, force_align=args.force_align
                    )
                with sample_timer.track("2. Candidate Pre-screening", note=f"pipeline={args.pipeline}"):
                    call_cns = pipeline.call_cnv(bam_file, base, threads=args.threads)
            else:
                sample_timer.record_stage("1. Read Alignment & Sorting (BWA-MEM)", 0.0, note="Reused existing BAM")
                sample_timer.record_stage("2. Candidate Pre-screening", 0.0, note="Reused cached call.cns")

            candidates = pipeline.extract_candidates(
                call_cns,
                min_log2=args.min_log2,
                min_size=args.min_cnv_size,
                max_size=args.max_cnv_size,
                sample_name=base,
            )

            if not candidates:
                logger.info(f"No candidates prioritized for {base}, skipping downstream inference.")
                sample_timer.record_stage("3. Candidate Sequence Extraction", 0.0, note="0 candidates")
                sample_timer.record_stage("4. ResNet-ConvSA Model Inference", 0.0, note="skipped")
                sample_timer.record_stage("5. Output Generation & Cleanup", 0.0, note="no output")
                if args.cleanup:
                    pipeline.cleanup_sample(base, keep_bam=args.keep_bam)
                sample_timer.print_summary(logger=logger)
                sample_timer.export_tsv(output_dir / f"{base}_timing_summary.tsv")
                cohort_timer.add_sample_timer(sample_timer)
                continue

            logger.info(f"{len(candidates)} candidate region(s) prioritized for {base}")

            temp_fa = temp_dir / f"{base}_candidates.fa"
            with sample_timer.track("3. Candidate Sequence Extraction", note=f"candidates={len(candidates)}"):
                n_written = pipeline.extract_sequences(candidates, temp_fa)

            if n_written == 0:
                logger.warning(f"No sequences extracted for {base}")
                sample_timer.record_stage("4. ResNet-ConvSA Model Inference", 0.0, note="skipped")
                sample_timer.record_stage("5. Output Generation & Cleanup", 0.0, note="no output")
                if args.cleanup:
                    pipeline.cleanup_sample(base, keep_bam=args.keep_bam)
                sample_timer.print_summary(logger=logger)
                sample_timer.export_tsv(output_dir / f"{base}_timing_summary.tsv")
                cohort_timer.add_sample_timer(sample_timer)
                continue

            passed_bed = []
            passed_fasta = []

            with sample_timer.track("4. ResNet-ConvSA Model Inference", note=f"regions={n_written}, batch={batch_size}"):
                pbar = tqdm(
                    total=n_written,
                    desc=f"Evaluating candidates ({base})",
                    unit="region",
                )
                for regions, seq_clean, chrom_info, rec_idx in predict_long_stream_fn(
                    iter_fasta_file(temp_fa),
                    model,
                    device,
                    ecc_class_index,
                    limit=args.limit,
                    batch_size=batch_size,
                    min_region_len=args.min_region_len,
                ):
                    chrom = chrom_info.get("chrom", "")
                    if chrom_info.get("has_position", False):
                        base_offset = max(0, chrom_info.get("start", 1) - 1)
                    else:
                        base_offset = 0

                    for item in regions:
                        if len(item) == 3:
                            rs, re, sc = item
                        else:
                            rs, re = item
                            sc = 1.0
                        abs_s = base_offset + rs
                        abs_e = base_offset + re
                        cand_id = f"microDNA_{base}_cand{len(passed_bed)+1}"
                        passed_bed.append((chrom, abs_s, abs_e, cand_id, sc))
                        passed_fasta.append(
                            (f">{cand_id}|{chrom}:{abs_s}-{abs_e}|score={sc:.4f}", seq_clean[rs:re])
                        )
                    pbar.update(1)
                    pbar.set_postfix({"identified": len(passed_bed)})
                pbar.close()

            with sample_timer.track("5. Output Generation & Cleanup", note=f"microDNAs={len(passed_bed)}"):
                final_bed = output_dir / f"{base}_microDNA.bed"
                final_fa = output_dir / f"{base}_microDNA.fasta"

                with open(final_bed, "w", encoding="utf-8") as bf:
                    for row in passed_bed:
                        if len(row) == 5:
                            bf.write(f"{row[0]}\t{row[1]}\t{row[2]}\t{row[3]}\t{row[4]:.4f}\n")
                        else:
                            bf.write(f"{row[0]}\t{row[1]}\t{row[2]}\n")

                with open(final_fa, "w", encoding="utf-8") as ff:
                    for hdr, seq in passed_fasta:
                        ff.write(hdr + "\n")
                        for i in range(0, len(seq), 70):
                            ff.write(seq[i : i + 70] + "\n")

                if args.cleanup:
                    pipeline.cleanup_sample(base, keep_bam=args.keep_bam)

            logger.info(f"Sample {base}: {len(passed_bed)} MicroDNA(s) identified.")
            logger.info(f"  BED  -> {final_bed}")
            logger.info(f"  FASTA-> {final_fa}")

            # Print and export per-sample stage timing summary
            sample_timer.print_summary(logger=logger)
            sample_timing_tsv = output_dir / f"{base}_timing_summary.tsv"
            sample_timer.export_tsv(sample_timing_tsv)
            logger.info(f"  Timing -> {sample_timing_tsv}")
            cohort_timer.add_sample_timer(sample_timer)

        except Exception as e:
            logger.error(f"Failed processing {base}: {e}", exc_info=True)

    if len(cohort_timer.sample_timers) > 0:
        logger.info("\n" + "=" * 80)
        logger.info("BATCH COHORT TIMING SUMMARY")
        logger.info("=" * 80)
        cohort_timer.print_summary(logger=logger)
        batch_tsv = output_dir / "batch_timing_summary.tsv"
        cohort_timer.export_tsv(batch_tsv)
        logger.info(f"[+] Cohort execution timing summary saved to: {batch_tsv}\n")

    logger.info("All samples processed.")


if __name__ == "__main__":
    main()