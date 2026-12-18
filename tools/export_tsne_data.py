#!/usr/bin/env python3
"""tools/export_tsne_data.py  --  perch-hoplite

Export the embeddings and labels of every annotated window in one hoplite DB
to a single .npz, so a t-SNE (or any other projection) can be computed off the
spark. Read-only: opens hoplite.sqlite read-only and the usearch index as a
memory-mapped view. Writes only the output file.

Same join as tools/plot_tsne.py (annotation -> window by recording_id and the
offsets blob), and the same usearch key (window id).

Usage:
    python3 tools/export_tsne_data.py \
        --db-dir /mnt/PAM_Analysis/perch-hoplite/db/MARS_combined_3month_32kHz_norm_v3_apr2026 \
        --output /mnt/PAM_Analysis/perch-hoplite/results/tsne_v10_training_labels.npz

Output arrays (one row per annotation that has an embedding):
    embeddings   float32 [N, 1536]
    label        str     annotation label (e.g. orca_call)
    label_type   int     1 = positive, 2 = negative (as stored in the DB)
    annotation_id, window_id   int
    filename     str     recording filename
    offset_s     float   window start within the recording (s)
    month        str     YYYY-MM from the filename
"""
import argparse
import os
import re
import sqlite3
import struct
import sys
from collections import Counter

import numpy as np

_TS = re.compile(r"MARS_(\d{4})(\d{2})\d{2}_\d{6}")


def decode_offset(blob):
    """offsets blob is little-endian float64 (see tools/export_slim_npz.py)."""
    if blob is None:
        return float("nan")
    if isinstance(blob, (int, float)):
        return float(blob)
    return struct.unpack("<d", bytes(blob)[:8])[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    db_path = os.path.join(args.db_dir, "hoplite.sqlite")
    index_path = os.path.join(args.db_dir, "usearch.index")
    for p in (db_path, index_path):
        if not os.path.exists(p):
            sys.exit(f"ERROR: not found: {p}")
    if os.path.exists(args.output):
        sys.exit(f"ERROR: output already exists, not overwriting: {args.output}")

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    n_ann = con.execute("SELECT COUNT(*) FROM annotations").fetchone()[0]
    rows = con.execute("""
        SELECT a.id, a.label, a.label_type, w.id, r.filename, w.offsets
        FROM annotations a
        JOIN recordings r ON r.id = a.recording_id
        JOIN windows w ON w.recording_id = a.recording_id
            AND w.offsets = a.offsets
        ORDER BY a.id
    """).fetchall()
    con.close()
    print(f"annotations in DB:            {n_ann}")
    print(f"annotations joined to window: {len(rows)}")

    from usearch.index import Index
    index = Index.restore(index_path, view=True)

    keep, embs, missing = [], [], 0
    for ann_id, label, ltype, wid, fname, off in rows:
        vec = index[wid]
        if vec is None:
            missing += 1
            continue
        embs.append(np.asarray(vec, dtype=np.float32))
        keep.append((ann_id, label, ltype, wid, fname, decode_offset(off)))
    print(f"missing embeddings:           {missing}")
    if not keep:
        sys.exit("ERROR: nothing to export")

    emb = np.stack(embs)
    ann_id, label, ltype, wid, fname, off = zip(*keep)
    month = []
    for f in fname:
        m = _TS.search(f)
        month.append(f"{m.group(1)}-{m.group(2)}" if m else "unknown")

    np.savez_compressed(
        args.output,
        embeddings=emb,
        label=np.array(label),
        label_type=np.array(ltype, dtype=np.int64),
        annotation_id=np.array(ann_id, dtype=np.int64),
        window_id=np.array(wid, dtype=np.int64),
        filename=np.array(fname),
        offset_s=np.array(off, dtype=np.float64),
        month=np.array(month),
    )

    print(f"\nexported {emb.shape[0]} rows, embedding dim {emb.shape[1]}")
    print("counts by label / label_type:")
    for (lbl, lt), n in sorted(Counter(zip(label, ltype)).items()):
        print(f"  {lbl:15s} type {lt}: {n}")
    print("counts by month:")
    for mo, n in sorted(Counter(month).items()):
        print(f"  {mo}: {n}")
    dup = sum(c - 1 for c in Counter(wid).values() if c > 1)
    print(f"windows with more than one annotation (extra rows): {dup}")
    print(f"wrote {args.output}  ({os.path.getsize(args.output) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

