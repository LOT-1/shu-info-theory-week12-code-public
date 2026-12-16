# -*- coding: utf-8 -*-
"""把 HotpotQA 官方 dev distractor JSON 转成项目使用的 Parquet。

官方文件：hotpot_dev_distractor_v1.json（https://hotpotqa.github.io/）
用法：python code/prepare_data.py --input data/hotpot_dev_distractor_v1.json \
          --output data/hotpot_dev_distractor_v1.parquet
"""
import argparse
import hashlib
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        raw = json.load(f)
    rows = []
    for r in raw:
        titles = [c[0] for c in r["context"]]
        sentences = [list(c[1]) for c in r["context"]]
        sf_titles = [s[0] for s in r["supporting_facts"]]
        sf_ids = [int(s[1]) for s in r["supporting_facts"]]
        rows.append({
            "id": r["_id"],
            "question": r["question"],
            "answer": r["answer"],
            "type": r["type"],
            "level": r["level"],
            "supporting_facts": {"title": sf_titles, "sent_id": sf_ids},
            "context": {"title": titles, "sentences": sentences},
        })
    table = pa.Table.from_pylist(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    pq.write_table(table, args.output)
    print("wrote %s: %d rows" % (args.output, len(rows)))
    print("input  sha256:", sha256(args.input))
    print("output sha256:", sha256(args.output))


if __name__ == "__main__":
    main()