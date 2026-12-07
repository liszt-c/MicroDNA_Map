"""Sequence preprocessing, FASTA header parsing, and one-hot encoding utilities."""
import random
import re
import numpy as np

from config import SEQUENCE_LENGTH

# Nucleotide row mapping: A=0, T=1, C=2, G=3
_BASE_TO_ROW = {ord('A'): 0, ord('T'): 1, ord('C'): 2, ord('G'): 3}


def clean_sequence(seq: str) -> str:
    """Strip whitespace and normalize nucleotides to uppercase."""
    seq = seq.replace(" ", "").replace("\t", "") \
             .replace("\n", "").replace("\r", "")
    return seq.upper()


def encode_sequence(seq: str, length: int = SEQUENCE_LENGTH) -> np.ndarray:
    """Convert a DNA sequence into a (4, length) float32 one-hot matrix.

    Sequences shorter than `length` are centered and padded bilaterally with random
    nucleotides; longer sequences are cropped to their central `length` bases.
    Ambiguous bases (e.g., N) remain zero vectors.
    """
    seq = clean_sequence(seq)
    n = len(seq)
    data = np.zeros((4, length), dtype=np.float32)

    if n == 0:
        rows = np.random.randint(0, 4, size=length)
        data[rows, np.arange(length)] = 1.0
        return data

    codes = np.frombuffer(seq.encode('ascii', errors='replace'), dtype=np.uint8).astype(np.int16)
    rows = np.full(n, -1, dtype=np.int16)
    for code, r in _BASE_TO_ROW.items():
        rows[codes == code] = r

    if n <= length:
        fund = (length - n) // 2

        if fund > 0:
            noise = np.random.randint(0, 4, size=fund)
            data[noise, np.arange(fund)] = 1.0

        valid = rows >= 0
        if valid.any():
            cols = fund + np.nonzero(valid)[0]
            data[rows[valid], cols] = 1.0

        remaining = length - n - fund
        if remaining > 0:
            start = fund + n
            noise = np.random.randint(0, 4, size=remaining)
            data[noise, start + np.arange(remaining)] = 1.0
    else:
        fund = (n - length) // 2
        sub_rows = rows[fund:fund + length]
        valid = sub_rows >= 0
        if valid.any():
            data[sub_rows[valid], np.nonzero(valid)[0]] = 1.0

    return data


def encode_sequence_full(seq: str) -> np.ndarray:
    """One-hot encode a full-length DNA sequence to (4, len(seq)) float32.

    Uses direct ASCII byte masking to build full-sequence tensors prior to strided window slicing.
    """
    n = len(seq)
    full_onehot = np.zeros((4, n), dtype=np.float32)
    if n == 0:
        return full_onehot
    codes = np.frombuffer(seq.encode('ascii', errors='replace'), dtype=np.uint8)
    for code, r in _BASE_TO_ROW.items():
        full_onehot[r, codes == code] = 1.0
    return full_onehot


def parse_fasta_header(header: str) -> dict:
    """Parse genomic coordinates, sequence ID, and class label from FASTA headers.

    Supports formats produced by process_data.py, samtools faidx, and upstream pipelines:
      >SampleID|chr1:100-200|eccDNA
      >chr1:100-200
      >candidate_0_chr1:100-200
      >chr13:52514242.0-52514642.0
    """
    info = {"id": "", "chrom": "", "start": 0, "end": 0,
            "has_position": False, "label": None}

    h = header.lstrip('>').strip()
    if not h:
        return info

    segments = [s.strip() for s in h.split('|') if s.strip()]

    # Parse coordinates (tolerant of trailing '.0' float formatting)
    for seg in segments:
        match = re.search(r"([^:|\s]+):(\d+)(?:\.\d+)?-(\d+)(?:\.\d+)?", seg)
        if match:
            chrom_part = match.group(1).strip()
            # Strip prefix tokens before '_' (e.g., candidate_0_chr1 -> chr1)
            if '_' in chrom_part:
                chrom_name = chrom_part.rsplit('_', 1)[-1]
            else:
                chrom_name = chrom_part
                
            info['chrom'] = chrom_name
            info['start'] = int(match.group(2))
            info['end'] = int(match.group(3))
            info['has_position'] = True
            break

    # Parse label tag
    for seg in segments[1:] if len(segments) > 1 else []:
        sl = seg.lower()
        if 'ecc' in sl:
            info['label'] = 1
            break
        if 'other' in sl or 'genomic' in sl:
            info['label'] = 0
            break

    # Parse record identifier
    if len(segments) > 1:
        info['id'] = segments[0].split(':')[0].split()[0]
    else:
        info['id'] = h.split()[0].split(':')[0]

    return info