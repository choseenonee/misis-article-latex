# -*- coding: utf-8 -*-
"""Recompute all reported groups and validate stored outputs independently."""
import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', type=Path)
    parser.add_argument('--summary', type=Path)
    args = parser.parse_args()
    with args.runs.open(encoding='utf-8', newline='') as stream:
        all_rows = list(csv.DictReader(stream))
    rows = [row for row in all_rows if row['phase'] == 'measure']
    assert len(all_rows) == 123 and len(rows) == 120
    errors = Counter()
    for row in rows:
        allowed = {f'T{i:03}' for i in range(int(row['candidates']))}
        try:
            output = json.loads(row['output'])
            valid = (isinstance(output, list) and len(output) == 5
                     and all(isinstance(item, str) for item in output)
                     and len(set(output)) == 5 and set(output).issubset(allowed))
            if not valid:
                errors['objects' if output and isinstance(output, list)
                       and all(isinstance(item, dict) for item in output)
                       else 'other_json'] += 1
        except (ValueError, TypeError):
            valid = False
            errors['markdown_fence' if row['output'].startswith('```') else 'invalid_json'] += 1
        assert valid == (row['valid'] == 'True'), 'Stored validity disagrees with output'
        assert not row['error']
        assert row['returned_model'] == 'lovedheart/Qwen3.5-9B-FP8'
    summary = []
    for n in (10, 30, 60):
        for c in (1, 4):
            group = [r for r in rows if int(r['candidates']) == n and int(r['concurrency']) == c]
            assert len(group) == 20
            assert sorted(int(r['repeat']) for r in group) == list(range(20))
            assert len({r['group_seconds'] for r in group}) == 1
            times = sorted(float(r['seconds']) for r in group)
            summary.append(dict(candidates=n, concurrency=c, requests=20,
                p50_seconds=round(statistics.median(times), 3),
                p95_seconds=round(times[math.ceil(.95 * len(times)) - 1], 3),
                max_seconds=round(max(times), 3),
                requests_per_second=round(20 / float(group[0]['group_seconds']), 2),
                valid=sum(r['valid'] == 'True' for r in group)))
    for row in summary:
        print(row)
    print('Invalid outputs:', dict(errors))
    if args.summary:
        with args.summary.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)


if __name__ == '__main__':
    main()
