import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

from src.data import DEVIGN


def main():
    parser = argparse.ArgumentParser(description='Intersect the two published Croft Devign UID lists')
    parser.add_argument('archive', type=Path, help='Figshare file 40838765')
    parser.add_argument('--original', type=Path, default=DEVIGN.with_name('dataset.json'))
    parser.add_argument('--output', type=Path, default=DEVIGN)
    args = parser.parse_args()
    with args.original.open(encoding='utf-8') as stream:
        original = json.load(stream)
    csv.field_size_limit(10_000_000)
    allowed = []
    with ZipFile(args.archive) as package:
        for table in ('consistent_datasets', 'unique_datasets'):
            ids = set()
            with package.open(f'reproduction_package/results/{table}/Devign.csv') as member:
                for row in csv.DictReader(io.TextIOWrapper(member, encoding='utf-8-sig', newline='')):
                    uid = int(row['UID'])
                    if uid in ids or not 0 <= uid < len(original):
                        raise ValueError(f'{table}: duplicate or out-of-range UID {uid}')
                    item = original[uid]
                    if (row['ID'], row['Function'], int(row['Vulnerable'])) != (
                        item['commit_id'], item['func'], item['target']
                    ):
                        raise ValueError(f'{table}: local code, label or commit disagrees at UID {uid}')
                    ids.add(uid)
            allowed.append(ids)
            print(f'{table}: {len(ids)} validated UIDs')
    selected = sorted(allowed[0] & allowed[1])
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump([{'uid': uid, **original[uid]} for uid in selected], stream, ensure_ascii=False)
        stream.write('\n')
    print(f'{len(selected)} functions written to {args.output}')


if __name__ == '__main__':
    main()
