"""Select which rows to process on training acquisitions only, then read sealed new-row scores."""
import argparse
import csv
import json
from statistics import mean

import numpy as np
import 最小方差 as cfg
from 路径开运算 import opening


DECISIONS=cfg.HERE/'逐行建模决定.csv'
NEW_ROWS=(1,3,4,5,7,8)


def choose():
    summary=json.loads((cfg.MAIN/'问题二/结果/summary.json').read_text())
    lines=[(summary[k]['y_at_60_cm'],summary[k]['slope']) for k in ('front','rear')]
    gain=cfg.frozen.gain_curve(summary['gain_fit']['exponent'],summary['gain_fit']['min_calibration_cm'])
    model=dict(np.load(cfg.MAIN/'问题一/结果/改进验证/calibration_model.npz'))
    attachment=next((cfg.ROOT/'竞赛题目').glob('A*/附件'))
    scans=cfg.frozen.inventory(next(attachment.glob('附件3*/墙体')))
    conditions=[];decisions=[]
    for row in range(1,9):
        spec,ant=cfg.frozen.front_end(scans,model,row,cfg.TRAIN)
        narrow=cfg.frozen.parts(spec,ant,.25,True);wide=cfg.frozen.parts(spec,ant,.8)
        choices=[]
        for k in range(2):
            ids=cfg.TRAIN[k::2];c=cfg.frozen.components(narrow,ids)
            orig=cfg.frozen.render(c,cfg.frozen.SOFT_DAX);base=cfg.frozen.render(c,cfg.frozen.BASE)
            broad=cfg.frozen.components(wide,ids)[0]; new=opening(orig,17)
            b=cfg.measure(orig,base,broad,orig,lines,gain);o=cfg.measure(new,base,broad,orig,lines,gain)
            delta=o['rear_rival_db']-b['rear_rival_db'];passed=delta>=.25 and bool(o['strict_cover'])
            conditions.append(dict(row=row,fold=k+1,receivers=len(ant),delta_db=delta,
                front_before=b['front_cols'],front_after=o['front_cols'],rear_before=b['rear_cols'],rear_after=o['rear_cols'],
                front_overlap=o['dax_front_overlap'],rear_overlap=o['dax_rear_overlap'],cover=o['strict_cover'],pass_fold=int(passed)))
            choices.append(passed)
        decisions.append(dict(row=row,receivers=len(ant),enable=int(all(choices))))
    cfg.write('逐行建模评分.csv',conditions);cfg.write(DECISIONS.name,decisions)
    print(decisions)


def score():
    with DECISIONS.open() as f:
        enable={int(r['row']):bool(int(r['enable'])) for r in csv.DictReader(f)}
    with (cfg.HERE/'路径全行外推.csv').open() as f:
        new=[r for r in csv.DictReader(f) if r['method']=='horizontal']
    table=[]
    for r in new:
        row=int(r['row']);d=float(r['delta_db'])
        table.append(dict(row=row,primary_unseen=int(row in NEW_ROWS),enable=int(enable[row]),dax_db=r['DAX_db'],
          all_on_delta_db=d,all_off_delta_db=0.,adaptive_delta_db=d if enable[row] else 0.,
          adaptive_front_cols=r['front_cols'] if enable[row] else r['original_front_cols'],
          adaptive_rear_cols=r['rear_cols'] if enable[row] else r['original_rear_cols'],
          adaptive_keeps_dax_coverage=int(bool(int(r['deterministic_cover_pass'])) or not enable[row])))
    cfg.write('逐行冻结评分.csv',table)
    results=[]
    for key in ['all_off','all_on','adaptive']:
        vals=[r[f'{key}_delta_db'] for r in table if r['primary_unseen']]
        results.append(dict(policy=key,mean_delta_db=mean(vals),worst_delta_db=min(vals),
                            improved=sum(x>0 for x in vals),worse=sum(x<0 for x in vals),unchanged=sum(x==0 for x in vals)))
    cfg.write('六行策略汇总.csv',results);print(results)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['choose','score']);args=p.parse_args()
    (choose if args.stage=='choose' else score)()
