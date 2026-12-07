#!/usr/bin/env python3
"""Export the frozen 1.7B forecast to CSV and rebuild the cross-size tables.

The bundled JSON is a redacted derivative of the write-once original (whose SHA-256 is in
data/frozen_1.7b/manifest.json under 'original'; the authors keep the original): server path
prefixes and a few internal notes inside strings are replaced; keys, order and numbers are
unchanged. It is only read here, after its SHA-256 check. data/frozen_forecasts_17b.csv holds, per configuration, the
ex-ante time forecast, its phase split, the linear parameter-count baseline, and the
secondary request-idle and memory forecasts. The paper's tables come from scripts/size_tables.py.

Usage: python scripts/build_frozen_forecast.py
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/frozen_1.7b'
sys.path.insert(0, str(ROOT / 'scripts'))
import size_tables  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.parse_args()
    manifest = json.loads((DATA / 'manifest.json').read_text())
    for name, expected in manifest['sha256'].items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == expected, name
    document = json.loads((DATA / manifest['prediction_file']).read_text())
    assert document['target_measurements_at_freeze'] == []
    assert document['secondary']['failures'] == []
    layout = document['layouts'][0]['name']
    assert layout == '1gpu-fsdp2-offload'
    rows = document['exante'][layout]
    assert len(rows) == 63 and all(r['sec_per_step'] > 0 for r in rows)

    def index(items):
        return {(r['algo'], r['scheduler'], r['variant']): r for r in items}
    baseline = index(document['baseline'][layout])
    idle = index(document['secondary']['idle']['predictions'][layout])
    memory = index(document['secondary']['memory']['predictions'][layout])
    idle_key = document['options']['idle_primary']
    out = []
    for r in rows:
        k = (r['algo'], r['scheduler'], r['variant'])
        out.append(dict(r, linear_sec_per_step=baseline[k]['sec_per_step'], linear_speedup_vs_sync=baseline[k]['speedup_vs_sync'],
                        req_idle_pred=idle[k][idle_key], req_idle_anchored_pred=idle[k]['req_idle_anchored'],
                        mem_train_alloc_peak_gib=memory[k]['mem_train_alloc_peak_gib'], mem_device_peak_gib=memory[k]['mem_device_peak_gib'],
                        mem_feasible=memory[k]['feasible']))
    fields = ['algo', 'scheduler', 'variant', 'token_source', 'gen_s', 'train_s', 'other_s', 'sec_per_step', 'gpu_h_50', 'speedup_vs_sync',
              'linear_sec_per_step', 'linear_speedup_vs_sync', 'req_idle_pred', 'req_idle_anchored_pred',
              'mem_train_alloc_peak_gib', 'mem_device_peak_gib', 'mem_feasible']
    with (ROOT / 'data/frozen_forecasts_17b.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(out)
    size_tables.build(ROOT)
    size_tables.build_static(ROOT)
    print('Verified bundled frozen hashes (redacted JSON %s...; original %s...); exported 63 forecast rows; rebuilt cross-size tables.'
          % (manifest['sha256'][manifest['prediction_file']][:16], manifest['original']['sha256'][:16]))


if __name__ == '__main__':
    main()
