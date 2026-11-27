"""核对选定日期最后一道精炼工位到连铸的实绩，需要 openpyxl。"""
import argparse
from collections import Counter, defaultdict
from datetime import date, datetime
from itertools import combinations
from pathlib import Path
from statistics import median
from openpyxl import load_workbook


def read_rows(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook.active
        sheet.reset_dimensions()  # 部分原表的 dimension 声明小于真实区域。
        rows = sheet.values
        header = next(rows)
        for row in rows:
            yield dict(zip(header, row))
    finally:
        workbook.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_directory', type=Path)
    parser.add_argument('--day', type=date.fromisoformat, default=date(2026, 10, 11))
    args = parser.parse_args()
    refining = defaultdict(list)
    casting = defaultdict(list)
    for path in sorted(args.data_directory.glob('*#*.xlsx')):
        station = path.stem
        for row in read_rows(path):
            heat = row['熔炼号']
            if not heat:
                continue
            if station.endswith('连铸'):
                casting[heat].append((row, station))
                continue
            field = 'LF重包从待机位吊起时间' if station.endswith('LF') else '重包从RH吊起时间'
            if row[field]:
                refining[heat].append((datetime.fromisoformat(row[field]), station, row['吊包天车']))
    trips = []
    eligible = 0
    for heat, records in casting.items():
        if len(records) != 1:
            continue
        row, destination = records[0]
        if not row['重包到铸机接受位座包时间']:
            continue
        end = datetime.fromisoformat(row['重包到铸机接受位座包时间'])
        if end.date() != args.day:
            continue
        eligible += 1
        if not refining[heat]:
            continue
        start, source, crane = max(refining[heat], key=lambda trip: trip[0])
        if start < end and crane == row['放包天车'] and crane in {'3#450','4#450','5#450'}:
            trips.append((start, end, source, destination, crane, heat))
    print('日期、单条连铸记录并有座包时刻的炉数、成功配对段数', args.day, eligible, len(trips))
    if not trips:
        return
    durations = [(end-start).total_seconds()/60 for start, end, *_ in trips]
    print('各车任务数', Counter(t[4] for t in trips))
    print('时长中位数（分钟）', round(median(durations), 2))
    events = sorted([(t[0], 1) for t in trips] + [(t[1], -1) for t in trips])
    active = peak = 0
    for _, change in events:
        active += change
        peak = max(active, peak)
    overlapping = [(a, b) for a, b in combinations(trips, 2)
                   if max(a[0], b[0]) < min(a[1], b[1])]
    print('最高同时吊运数、重叠区间对数、同车时间重叠对数',
          peak, len(overlapping), sum(a[4] == b[4] for a, b in overlapping))


if __name__ == '__main__':
    main()
