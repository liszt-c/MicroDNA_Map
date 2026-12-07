"""Shared utilities for FASTA/BAM I/O, BWA indexing, CPU thread clamping, and stage timing."""
import logging
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np


def setup_logger(name: str, log_file: Optional[Path] = None, level=logging.INFO) -> logging.Logger:
    """Configure a logger without adding duplicate handlers."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    logger.propagate = False
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def configure_cpu_threads(
    requested_threads: Optional[int] = None,
    logger: Optional[logging.Logger] = None
) -> int:
    """Clamp PyTorch intra-op CPU threads to physical core count.

    For narrow-channel 1D CNNs on SMT/Hyper-Threading CPUs, exceeding physical cores
    increases thread-synchronization overhead and can degrade CPU throughput.
    """
    physical_cores = None
    try:
        import psutil
        physical_cores = psutil.cpu_count(logical=False)
    except Exception:
        pass
    if not physical_cores or physical_cores < 1:
        logical = os.cpu_count() or 4
        physical_cores = max(1, logical // 2) if logical > 1 else 1

    if requested_threads is not None and requested_threads > 0:
        target_threads = min(requested_threads, physical_cores)
        if requested_threads > physical_cores and logger:
            logger.info(
                f"[CPU Optimization] Requested {requested_threads} threads, detected {physical_cores} physical cores. "
                f"Clamping PyTorch intra-op threads to {target_threads} to reduce multi-thread contention and synchronization overhead."
            )
    else:
        target_threads = physical_cores

    try:
        import torch
        torch.set_num_threads(target_threads)
        interop = min(4, max(1, target_threads // 4))
        try:
            torch.set_num_interop_threads(interop)
        except RuntimeError:
            pass  # Already set or cannot change after initialization
        if logger:
            logger.info(f"[CPU Optimization] PyTorch threads set: intra_op={target_threads}, inter_op={torch.get_num_interop_threads()}")
    except ImportError:
        pass

    return target_threads


def run_command(cmd: list, check: bool = True, cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
    """Execute an external command safely using argument lists (no shell invocation)."""
    try:
        result = subprocess.run(
            cmd,
            check=check,
            capture_output=True,
            text=True,
            cwd=str(cwd) if cwd else None
        )
        return result
    except subprocess.CalledProcessError as e:
        sys.stderr.write(f"[ERROR] Command failed: {' '.join(map(str, cmd))}\n")
        sys.stderr.write(f"[ERROR] returncode={e.returncode}\n")
        if e.stdout:
            sys.stderr.write(f"[ERROR] stdout: {e.stdout[-2000:]}\n")
        if e.stderr:
            sys.stderr.write(f"[ERROR] stderr: {e.stderr[-2000:]}\n")
        raise
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Executable not found: '{cmd[0]}'. "
            f"Please install it or set the full path in config.py"
        )


def parse_fasta_text(text: str):
    """Parse FASTA-formatted text into a list of (header, sequence) tuples."""
    records = []
    header = None
    parts = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith('>'):
            if header is not None:
                records.append((header, ''.join(parts)))
            header = line
            parts = []
        else:
            parts.append(line)
    if header is not None:
        records.append((header, ''.join(parts)))
    return records


def parse_fasta_file(path: Path):
    """Load all FASTA records from a file into memory."""
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        return parse_fasta_text(f.read())


def iter_fasta_file(path: Path) -> Iterator[Tuple[str, str]]:
    """Stream (header, sequence) pairs lazily from a FASTA file."""
    path = Path(path)
    header = None
    parts = []
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if header is not None:
                    yield header, ''.join(parts)
                header = line
                parts = []
            else:
                if header is not None:
                    parts.append(line)
        if header is not None:
            yield header, ''.join(parts)


def read_fai(ref_fa: Path) -> dict:
    """Read a .fai index and return {'lengths': {chrom: length}, 'order': {chrom: index}}."""
    fai_path = Path(str(ref_fa) + '.fai')
    lengths, order = {}, {}
    if fai_path.exists():
        with open(fai_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                parts = line.rstrip('\n').split('\t')
                if len(parts) >= 2:
                    lengths[parts[0]] = int(parts[1])
                    order[parts[0]] = i
    return {'lengths': lengths, 'order': order}


def ensure_faidx(ref_fa: Path, samtools_bin: str = 'samtools') -> None:
    """Ensure a samtools .fai index exists for the reference FASTA."""
    ref_fa = Path(ref_fa)
    if not ref_fa.exists():
        raise FileNotFoundError(f"Reference genome not found: {ref_fa}")
    fai_path = Path(str(ref_fa) + '.fai')
    if not fai_path.exists():
        run_command([samtools_bin, 'faidx', str(ref_fa)])


def is_bam_valid(bam_path: Path, samtools_bin: str = 'samtools') -> bool:
    """Check whether a BAM file exists, is non-empty, and passes quick integrity validation."""
    bam_path = Path(bam_path)
    if not bam_path.exists() or bam_path.stat().st_size == 0:
        return False

    try:
        res = subprocess.run(
            [samtools_bin, "quickcheck", str(bam_path)],
            capture_output=True,
            text=True
        )
        if res.returncode == 0:
            return True
        return False
    except Exception:
        pass

    try:
        import pysam
        with pysam.AlignmentFile(str(bam_path), "rb") as bam:
            if not bam.header or not bam.references:
                return False
        return True
    except Exception:
        return False


def ensure_bam_index(bam_path: Path, samtools_bin: str = 'samtools') -> Path:
    """Ensure an up-to-date .bai index exists for the BAM file."""
    bam_path = Path(bam_path)
    if not bam_path.exists():
        raise FileNotFoundError(f"BAM file not found: {bam_path}")

    bai1 = Path(str(bam_path) + ".bai")
    bai2 = bam_path.with_suffix(".bai")

    bam_mtime = bam_path.stat().st_mtime
    for bai in [bai1, bai2]:
        if bai.exists() and bai.stat().st_size > 0 and bai.stat().st_mtime >= bam_mtime:
            return bai

    run_command([samtools_bin, "index", str(bam_path)])
    return bai1 if bai1.exists() else bai2


def check_bwa_index(ref_genome: Path) -> bool:
    """Check whether all five BWA index files exist and are non-empty."""
    ref_genome = Path(ref_genome)
    bwa_exts = [".amb", ".ann", ".bwt", ".pac", ".sa"]
    return all(Path(str(ref_genome) + ext).exists() and Path(str(ref_genome) + ext).stat().st_size > 0 for ext in bwa_exts)


def ensure_bwa_index(ref_genome: Path, bwa_bin: str = 'bwa') -> None:
    """Build the BWA index for `ref_genome` if any index files are missing."""
    ref_genome = Path(ref_genome)
    if not ref_genome.exists():
        raise FileNotFoundError(f"Reference genome not found: {ref_genome}")
    if check_bwa_index(ref_genome):
        return
    run_command([bwa_bin, "index", str(ref_genome)])


def extract_regions(ref_fa: Path, regions: list, samtools_bin: str = 'samtools'):
    """Fetch sequences for genomic intervals, preferring pysam.FastaFile over samtools CLI."""
    ref_fa = Path(ref_fa)
    ensure_faidx(ref_fa, samtools_bin)
    fai = read_fai(ref_fa)
    lengths, order = fai['lengths'], fai['order']
    if not lengths:
        raise FileNotFoundError(f".fai index missing for {ref_fa}, run ensure_faidx first")

    # Resolve chromosome name aliases across optional 'chr' prefixes and case
    known = set(lengths)
    chrom_cache = {}

    def resolve_chrom(chrom_str: str):
        c = str(chrom_str).strip()
        if not c or c.lower() in ('nan', 'none'):
            return None
        if c in chrom_cache:
            return chrom_cache[c]
        bare = c[3:] if c.lower().startswith('chr') else c
        candidates = [c, f"chr{bare}", bare, c.upper(), c.lower(),
                      f"chr{bare.upper()}", f"chr{bare.lower()}"]
        hit = next((cand for cand in dict.fromkeys(candidates) if cand in known), None)
        chrom_cache[c] = hit
        return hit

    valid = []
    skipped = []
    for region in regions:
        chrom, start, end = region
        target_chrom = resolve_chrom(chrom)
        if target_chrom is None:
            skipped.append((region, f"chrom '{chrom}' not in reference index"))
            continue
        max_len = lengths[target_chrom]
        s = max(1, int(start))
        e = min(int(end), max_len)
        if s > e:
            skipped.append((region, f"invalid coordinate range after clamping ({s}>{e})"))
            continue
        valid.append((region, target_chrom, s, e))

    if not valid:
        return {}, skipped

    # Prefer native pysam random-access fetch
    try:
        import pysam
        seq_map = {}
        with pysam.FastaFile(str(ref_fa)) as fa:
            for orig_key, c, s, e in valid:
                try:
                    # 1-based closed interval [s, e] maps to pysam 0-based half-open [s - 1, e)
                    seq = fa.fetch(c, s - 1, e)
                    seq_map[orig_key] = seq
                except Exception as err:
                    skipped.append((orig_key, f"pysam error: {err}"))
        return seq_map, skipped
    except ImportError:
        pass

    # Fallback: invoke samtools faidx -c so missing regions do not abort the batch
    valid.sort(key=lambda t: (order[t[1]], t[2]))
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='utf-8') as tf:
        for _, chrom, start, end in valid:
            tf.write(f"{chrom}:{start}-{end}\n")
        tf_path = tf.name

    try:
        result = run_command([samtools_bin, 'faidx', '-c', str(ref_fa), '-r', tf_path])
    finally:
        os.unlink(tf_path)

    records = parse_fasta_text(result.stdout)
    seq_map = {}
    for (orig_key, _c, _s, _e), (_hdr, seq) in zip(valid, records):
        seq_map[orig_key] = seq

    return seq_map, skipped


# =====================================================================
# Execution Timing Profiler
# =====================================================================

def format_duration(seconds: float) -> str:
    """Format elapsed seconds into a compact human-readable duration string."""
    if seconds < 0:
        return "0.00s"
    if seconds < 0.01:
        return f"{seconds * 1000.0:.1f}ms"
    if seconds < 60.0:
        return f"{seconds:.2f}s"
    if seconds < 3600.0:
        m = int(seconds // 60)
        s = seconds % 60
        return f"{m}m {s:04.1f}s"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}h {m:02d}m {s:04.1f}s"


class StageTimer:
    """Zero-dependency per-stage execution timer with table and TSV/CSV export."""

    def __init__(self, name: str = "Pipeline", title: Optional[str] = None):
        self.name = name
        self.title = title or f"EXECUTION TIMING SUMMARY: {name}"
        self.start_time = time.perf_counter()
        self.stages: List[Dict[str, Any]] = []
        self._current_stage: Optional[Dict[str, Any]] = None

    def start_stage(self, stage_name: str, note: str = "") -> None:
        """Begin timing a new stage, closing any active stage first."""
        if self._current_stage is not None:
            self.end_stage()
        self._current_stage = {
            "name": stage_name,
            "start": time.perf_counter(),
            "note": note,
        }

    def end_stage(self, note: Optional[str] = None) -> float:
        """Finish timing the active stage and record its duration."""
        if self._current_stage is None:
            return 0.0
        elapsed = time.perf_counter() - self._current_stage["start"]
        record = {
            "name": self._current_stage["name"],
            "duration": max(0.0, elapsed),
            "note": note if note is not None else self._current_stage["note"],
        }
        self.stages.append(record)
        self._current_stage = None
        return elapsed

    def record_stage(self, stage_name: str, duration: float, note: str = "") -> None:
        """Record an explicit duration (e.g., 0.0s for cache hits)."""
        self.stages.append({
            "name": stage_name,
            "duration": max(0.0, float(duration)),
            "note": note,
        })

    @contextmanager
    def track(self, stage_name: str, note: str = ""):
        """Context manager for timing a code block as a named stage."""
        t0 = time.perf_counter()
        meta = {"note": note}
        try:
            yield meta
        finally:
            elapsed = time.perf_counter() - t0
            self.stages.append({
                "name": stage_name,
                "duration": max(0.0, elapsed),
                "note": meta.get("note", note),
            })

    def get_total_duration(self) -> float:
        """Return total recorded duration in seconds."""
        if self.stages:
            return sum(s["duration"] for s in self.stages)
        return max(0.0, time.perf_counter() - self.start_time)

    def get_summary_table(self, title: Optional[str] = None, as_markdown: bool = False) -> str:
        """Render a formatted plain-text or Markdown timing summary table."""
        tbl_title = title or self.title
        total_sec = self.get_total_duration()

        if as_markdown:
            lines = [
                f"### {tbl_title}",
                "",
                "| Stage / Operation | Duration (s) | Formatted Time | Ratio (%) | Notes |",
                "| :--- | :---: | :---: | :---: | :--- |",
            ]
            for s in self.stages:
                dur = s["duration"]
                ratio = (dur / total_sec * 100.0) if total_sec > 0 else 0.0
                fmt_time = format_duration(dur)
                note_str = str(s.get("note", ""))
                lines.append(f"| {s['name']} | {dur:.2f} s | {fmt_time} | {ratio:.1f}% | {note_str} |")
            lines.append(f"| **Total Execution Time** | **{total_sec:.2f} s** | **{format_duration(total_sec)}** | **100.0%** | |")
            return "\n".join(lines)

        col_w_stage = 46
        col_w_dur = 14
        col_w_fmt = 16
        col_w_pct = 10
        col_w_note = 22

        total_width = col_w_stage + col_w_dur + col_w_fmt + col_w_pct + col_w_note + 4
        total_width = max(total_width, len(tbl_title) + 6)

        sep_double = "=" * total_width
        sep_single = "-" * total_width

        lines = [
            sep_double,
            f"{tbl_title.center(total_width)}",
            sep_double,
            f"{'Stage / Operation':<{col_w_stage}} {'Duration (s)':>{col_w_dur}} {'Time (Formatted)':>{col_w_fmt}} {'Ratio (%)':>{col_w_pct}}   {'Notes':<{col_w_note}}",
            sep_single,
        ]

        for s in self.stages:
            dur = s["duration"]
            ratio = (dur / total_sec * 100.0) if total_sec > 0 else 0.0
            fmt_time = format_duration(dur)
            dur_str = f"{dur:.2f} s"
            pct_str = f"{ratio:.1f}%"
            note_str = str(s.get("note", ""))
            lines.append(f"{s['name']:<{col_w_stage}} {dur_str:>{col_w_dur}} {fmt_time:>{col_w_fmt}} {pct_str:>{col_w_pct}}   {note_str:<{col_w_note}}")

        lines.append(sep_single)
        tot_dur_str = f"{total_sec:.2f} s"
        tot_fmt_str = format_duration(total_sec)
        lines.append(f"{'Total Execution Time':<{col_w_stage}} {tot_dur_str:>{col_w_dur}} {tot_fmt_str:>{col_w_fmt}} {'100.0%':>{col_w_pct}}")
        lines.append(sep_double)

        return "\n".join(lines)

    def print_summary(self, logger=None, title: Optional[str] = None) -> None:
        """Print or log the formatted timing summary table."""
        table_str = self.get_summary_table(title=title)
        if logger is not None:
            for line in table_str.splitlines():
                logger.info(line)
        else:
            print(table_str)

    def export_tsv(self, file_path: Union[str, Path]) -> Path:
        """Export stage timings as a TSV file."""
        p = Path(file_path).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        total_sec = self.get_total_duration()

        with open(p, "w", encoding="utf-8") as f:
            f.write("stage\tduration_seconds\tformatted_time\tratio_percent\tnotes\n")
            for s in self.stages:
                dur = s["duration"]
                ratio = (dur / total_sec * 100.0) if total_sec > 0 else 0.0
                f.write(f"{s['name']}\t{dur:.4f}\t{format_duration(dur)}\t{ratio:.2f}%\t{s.get('note', '')}\n")
            f.write(f"Total\t{total_sec:.4f}\t{format_duration(total_sec)}\t100.00%\t\n")
        return p

    def export_csv(self, file_path: Union[str, Path]) -> Path:
        """Export stage timings as a CSV file."""
        p = Path(file_path).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        total_sec = self.get_total_duration()

        with open(p, "w", encoding="utf-8") as f:
            f.write("stage,duration_seconds,formatted_time,ratio_percent,notes\n")
            for s in self.stages:
                dur = s["duration"]
                ratio = (dur / total_sec * 100.0) if total_sec > 0 else 0.0
                clean_name = f'"{s["name"]}"' if "," in s["name"] else s["name"]
                clean_note = f'"{s.get("note", "")}"' if "," in str(s.get("note", "")) else s.get("note", "")
                f.write(f"{clean_name},{dur:.4f},{format_duration(dur)},{ratio:.2f}%,{clean_note}\n")
            f.write(f"Total,{total_sec:.4f},{format_duration(total_sec)},100.00%,\n")
        return p

    def to_dict(self) -> Dict[str, Any]:
        """Export stage timings as a structured dictionary."""
        total_sec = self.get_total_duration()
        return {
            "name": self.name,
            "total_seconds": round(total_sec, 4),
            "total_formatted": format_duration(total_sec),
            "stages": [
                {
                    "stage": s["name"],
                    "duration_seconds": round(s["duration"], 4),
                    "formatted_time": format_duration(s["duration"]),
                    "ratio_percent": round((s["duration"] / total_sec * 100.0) if total_sec > 0 else 0.0, 2),
                    "notes": s.get("note", ""),
                }
                for s in self.stages
            ],
        }


class CohortTimer:
    """Aggregates StageTimer metrics across multiple samples for cohort summaries."""

    def __init__(self, title: str = "COHORT EXECUTION TIMING SUMMARY (WGS Pipeline)"):
        self.title = title
        self.sample_timers: List[StageTimer] = []
        self.start_time = time.perf_counter()

    def add_sample_timer(self, timer: StageTimer) -> None:
        self.sample_timers.append(timer)

    def get_summary_table(self) -> str:
        if not self.sample_timers:
            return "No sample timing records available."

        # Collect stage names in encounter order across all samples
        stage_names = []
        for t in self.sample_timers:
            for s in t.stages:
                if s["name"] not in stage_names:
                    stage_names.append(s["name"])

        total_wall_clock = time.perf_counter() - self.start_time
        lines = []

        col_sample = 20
        col_total = 18
        col_stage = 16

        total_width = col_sample + col_total + col_stage * min(4, len(stage_names)) + 4
        total_width = max(total_width, 88)

        sep_double = "=" * total_width
        sep_single = "-" * total_width

        lines.append(sep_double)
        lines.append(self.title.center(total_width))
        lines.append(sep_double)

        disp_stages = stage_names[:4]  # Display up to 4 stages individually; group remainder into Other
        has_other = len(stage_names) > 4
        headers = [f"{'Sample':<{col_sample}}", f"{'Total Time':>{col_total}}"]
        for st_name in disp_stages:
            short_st = (st_name[:col_stage-2] + "..") if len(st_name) > col_stage else st_name
            headers.append(f"{short_st:>{col_stage}}")
        if has_other:
            headers.append(f"{'Other Stages':>{col_stage}}")
        lines.append(" ".join(headers))
        lines.append(sep_single)

        sample_totals = []
        stage_durations = {st: [] for st in disp_stages}
        other_durations = []

        for st_timer in self.sample_timers:
            tot = st_timer.get_total_duration()
            sample_totals.append(tot)
            tot_str = f"{format_duration(tot)} ({tot:.1f}s)"

            row = [f"{st_timer.name:<{col_sample}}", f"{tot_str:>{col_total}}"]
            st_map = {s["name"]: s["duration"] for s in st_timer.stages}

            for st_name in disp_stages:
                dur = st_map.get(st_name, 0.0)
                stage_durations[st_name].append(dur)
                row.append(f"{dur:>{col_stage-1}.2f}s")

            if has_other:
                other_dur = sum(dur for name, dur in st_map.items() if name not in disp_stages)
                other_durations.append(other_dur)
                row.append(f"{other_dur:>{col_stage-1}.2f}s")

            lines.append(" ".join(row))

        lines.append(sep_single)

        if len(self.sample_timers) > 1:
            mean_tot = float(np.mean(sample_totals))
            std_tot = float(np.std(sample_totals))
            mean_row = [f"{'Mean ± Std':<{col_sample}}", f"{mean_tot:.1f} ± {std_tot:.1f}s".rjust(col_total)]
            for st_name in disp_stages:
                m = float(np.mean(stage_durations[st_name]))
                s = float(np.std(stage_durations[st_name]))
                mean_row.append(f"{m:.1f}±{s:.1f}s".rjust(col_stage))
            if has_other:
                m_oth = float(np.mean(other_durations))
                s_oth = float(np.std(other_durations))
                mean_row.append(f"{m_oth:.1f}±{s_oth:.1f}s".rjust(col_stage))
            lines.append(" ".join(mean_row))
            lines.append(sep_single)

        sum_tot = sum(sample_totals)
        lines.append(f"Cumulative Compute Time: {sum_tot:.2f} s ({format_duration(sum_tot)}) | Total Wall-clock: {total_wall_clock:.2f} s ({format_duration(total_wall_clock)})")
        lines.append(sep_double)

        return "\n".join(lines)

    def print_summary(self, logger=None) -> None:
        table_str = self.get_summary_table()
        if logger is not None:
            for line in table_str.splitlines():
                logger.info(line)
        else:
            print(table_str)

    def export_tsv(self, file_path: Union[str, Path]) -> Path:
        p = Path(file_path).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write("sample\ttotal_seconds\ttotal_formatted\tstages_breakdown_json\n")
            for t in self.sample_timers:
                dur = t.get_total_duration()
                stages_json = str({s["name"]: round(s["duration"], 2) for s in t.stages})
                f.write(f"{t.name}\t{dur:.4f}\t{format_duration(dur)}\t{stages_json}\n")
        return p
