"""Check frozen bipolicy panels against all existing seed-list strings."""
import hashlib
import json
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parents[4]


def list_strings(value):
    if isinstance(value, list):
        return set().union(*(set([x]) if isinstance(x, str) else list_strings(x) for x in value)) if value else set()
    if isinstance(value, dict):
        return set().union(*(list_strings(v) for v in value.values())) if value else set()
    return set()


def check():
    new = [ROOT / 'seeds/bipolicy' / (name + '.json') for name in ('BPMON1', 'BPTEST1')]
    paths = sorted(set((ROOT/'seeds').rglob('*.json')) |
                   set((ROOT/'game-v0.114.0/tools').rglob('*seed*.json')) |
                   set((ROOT/'seeds').rglob('*.txt')))
    old = {}
    for path in paths:
        if path in new:
            continue
        old[str(path.relative_to(ROOT))] = (list_strings(json.loads(path.read_text(encoding='utf-8')))
                                           if path.suffix == '.json' else set(path.read_text().splitlines()))
    existing = set().union(*old.values())
    report = {'existing_files': {p: len(v) for p, v in old.items()},
              'existing_distinct_strings': len(existing), 'new': {}}
    panels = []
    for path in new:
        rows = json.loads(path.read_text())['seeds']
        seeds = set(rows)
        panels.append(seeds)
        result = {'count': len(rows), 'duplicates': len(rows)-len(seeds),
                  'existing_overlap': len(seeds & existing),
                  'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        assert result['duplicates'] == result['existing_overlap'] == 0, result
        report['new'][path.name] = result
    report['between_new_pools_overlap'] = len(panels[0] & panels[1])
    assert report['between_new_pools_overlap'] == 0
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    report = check()
    text = json.dumps(report, indent=2) + '\n'
    if args.out:
        args.out.write_text(text)
    print(text, end='')
