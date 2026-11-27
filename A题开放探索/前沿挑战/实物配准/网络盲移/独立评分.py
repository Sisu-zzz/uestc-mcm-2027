"""Score only serialized, hash-checked network predictions against the official maps."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
DATA=Path('/Users/sisu/Datasets/数学建模公开基准/SingleTX-EISP')
PUBLISHED=HERE.parents[3]/'A题实跑/独立实测对标/结果/官方推理'


def main():
    rows=[]
    for line in (HERE/'预测封存.sha256').read_text().splitlines():
        digest,file=line.split();path=HERE/file
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        case=file.split('_')[0]
        target=np.load(DATA/f'data/test/IF/{case}/epsilon_gt.npy')[0].astype(float)
        with np.load(path) as pack:
            values={key:np.sqrt(np.mean(((pack[key]-target)/target)**2)) for key in ['baseline','selected']}
        nt=18 if case=='FTD' else 8
        original_metric=json.loads((PUBLISHED/f'{case}_N{nt}/metrics.json').read_text())['metrics']['rrmse']
        assert abs(values['baseline']-original_metric)<2e-7
        rows.append(dict(case=case,baseline_rrmse=values['baseline'],selected_rrmse=values['selected'],
                         delta_rrmse=values['selected']-values['baseline']))
    vals={k:np.mean([r[k] for r in rows]) for k in ('baseline_rrmse','selected_rrmse','delta_rrmse')}
    rows.append(dict(case='equal_mean',**vals))
    with (HERE/'名义图独立评分.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
    print(rows)

if __name__=='__main__':main()
