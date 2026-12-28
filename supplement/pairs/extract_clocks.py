"""Optional extraction from two read-only archived job folders.

Usage: python -B extract_clocks.py R18_VALIDATION_MATRIX R19_SCORES
The supplement already includes the derived, anonymized CSV.
"""
import csv
import json
import hashlib
import sys
from pathlib import Path

output = Path(__file__).resolve().parent / 'clock_records.csv'
records = []
for batch, root in zip(('R18', 'R19'), map(Path, sys.argv[1:3])):
    for path in sorted(root.glob('scan*/*.state.json' if batch == 'R18' else 'scan*/*.json')):
        info = json.loads(path.read_bytes())
        assert info['status'] == 'scored'
        case, mode = info['case'], info['mode']
        start = info['start' if batch == 'R19' else 'started']
        end = info['end' if batch == 'R19' else 'ended']
        seconds = peak = calls = digest = ''
        if ((batch == 'R18' and mode in ('native', 'graph_native', 'graph_corr'))
                or (batch == 'R19' and mode == 'complete')):
            receipt = root / case / mode / 'training_receipt.json'
            run = json.loads(receipt.read_bytes())
            assert run['mode'] == mode and run['iterations'] == 10000
            assert run['seed'] == 22 and run.get('seed_after_safe_state', 0) == 0
            assert run['warmup'].split('/')[-1] == case
            seconds = run['training_seconds']
            peak = run['peak_reserved_bytes']
            calls = run.get('propagation_calls', '')
            digest = hashlib.sha256(receipt.read_bytes()).hexdigest()
            if batch == 'R19':
                assert info['train_sha256'] == digest
                assert all(len(neighbors) == 2 for neighbors in run['graph'].values())
        records.append(dict(batch=batch, case=case, mode=mode, seed=info.get('seed', ''),
                            device=info['gpu'], worker_start=start, worker_end=end,
                            continuation_s=seconds, peak_reserved_bytes=peak, calls=calls,
                            receipt_sha256=digest, state_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
assert len(records) == 268 and sum(bool(row['receipt_sha256']) for row in records) == 88
with output.open('w', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
