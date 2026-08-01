#!/usr/bin/env python3
"""Regenerate data/verified_annotations.json from the public HF dataset.

The file is shipped with this package, so this script only needs to be run if
you want to verify it. Requires pyarrow (not needed for any analysis script).

    curl -sL "https://huggingface.co/api/datasets/princeton-nlp/SWE-bench_Verified/parquet/default/test/0.parquet" -o /tmp/v.parquet
    python3 tools/export_annotations.py /tmp/v.parquet data/verified_annotations.json
"""
import json, sys
import pyarrow.parquet as pq

src, dst = sys.argv[1], sys.argv[2]
t = pq.read_table(src).select(["instance_id", "difficulty", "created_at", "repo"]).to_pydict()
json.dump([{"id": i, "difficulty": d, "created_at": str(c), "repo": r}
           for i, d, c, r in zip(t["instance_id"], t["difficulty"], t["created_at"], t["repo"])],
          open(dst, "w"), indent=0)
print(f"wrote {dst}: {len(t['instance_id'])} instances")
