"""Small, atomic experiment records."""
import csv
import json
from pathlib import Path


def read(path):
    return Path(path).read_text(encoding='utf-8')


def read_json(path):
    return json.loads(read(path))


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, header, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)
    tmp.replace(path)


def table(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    write_csv(path, fields, ([r.get(k, '') for k in fields] for r in rows))


def protocol(path, config):
    path.mkdir(parents=True, exist_ok=True)
    target = path/'config.json'
    if target.exists():
        if read_json(target) != config:
            raise ValueError(f'Conflicting run configuration at {target}')
    else:
        write_json(target, config)
