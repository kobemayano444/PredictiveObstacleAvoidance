"""Summarize real Webots logs/CSVs into an evidence table.

Usage:
  python analysis/summarize_trials.py results/reactive_01.txt results/predictive_01.txt
  python analysis/summarize_trials.py results/predictive_01.csv

This script does NOT infer collision counts from depth. Collisions must be
assessed separately from video or a Supervisor contact-point measurement.
"""
import csv
import re
import sys
from pathlib import Path


def last_number(pattern, text):
    matches = re.findall(pattern, text, re.I)
    return float(matches[-1]) if matches else None


def parse_log(path):
    text = path.read_text(encoding='utf-8', errors='replace')
    is_predictive = 'PREDICTIVE' in text or 'PRED t=' in text
    lower = text.lower()
    if 'trial finished (success)' in lower or 'predictive trial success:' in lower:
        result = 'SUCCESS'
    elif 'recovery incomplete' in lower or 'trial failed' in lower:
        result = 'FAILED'
    elif 'stalled' in lower:
        result = 'STALLED'
    else:
        result = 'INCOMPLETE_OR_TRUNCATED'
    values = list(re.finditer(r'(?:Progress|progress)=(-?\d+(?:\.\d+)?)',text))
    offsets = re.findall(r'(?:Offset|offset)=(-?\d+(?:\.\d+)?)',text)
    t = last_number(r'PRED t=(\d+(?:\.\d+)?)',text)
    return {
        'file':path.name,'controller':'predictive' if is_predictive else 'reactive',
        'result':result,
        'last_progress_m':float(values[-1].group(1)) if values else '',
        'last_offset_m':float(offsets[-1]) if offsets else '',
        'sim_time_s_approx':t if t is not None else '',
        'max_abs_offset_m_observed':max((abs(float(x)) for x in offsets),default=''),
        'collisions':'NOT_MEASURED',
    }


def parse_csv(path):
    with path.open(newline='',encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return {'file':path.name, 'controller':'predictive', 'result':'NO_SAMPLES'}
    final = rows[-1]
    return {
        'file':path.name,'controller':'predictive',
        'result':'VERIFY_CONSOLE_RESULT',
        'last_progress_m':final['progress_m'],
        'last_offset_m':final['lateral_offset_m'],
        'sim_time_s_approx':final['time_s'],
        'max_abs_offset_m_observed':round(max(abs(float(r['lateral_offset_m'])) for r in rows),3),
        'collisions':'NOT_MEASURED',
    }


def main():
    if len(sys.argv)<2:
        raise SystemExit('Supply one or more .txt console logs or predictive .csv files')
    records = []
    for arg in sys.argv[1:]:
        path = Path(arg)
        records.append(parse_csv(path) if path.suffix.lower()=='.csv' else parse_log(path))
    columns = ['file','controller','result','last_progress_m','last_offset_m',
               'sim_time_s_approx','max_abs_offset_m_observed','collisions']
    output = Path('trial_summary.csv')
    with output.open('w',newline='',encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    for record in records:
        print(record)
    print('Saved:',output.resolve())

if __name__=='__main__':
    main()
