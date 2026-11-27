"""Unchanged path filter at all receiver heights, ordered by physical row number."""
import json
import numpy as np
import 最小方差 as cfg
from 路径开运算 import opening


def main():
    summary=json.loads((cfg.MAIN/'问题二/结果/summary.json').read_text())
    lines=[(summary[k]['y_at_60_cm'],summary[k]['slope']) for k in ('front','rear')]
    gain=cfg.frozen.gain_curve(summary['gain_fit']['exponent'],summary['gain_fit']['min_calibration_cm'])
    model=dict(np.load(cfg.MAIN/'问题一/结果/改进验证/calibration_model.npz'))
    attachment=next((cfg.ROOT/'竞赛题目').glob('A*/附件'))
    scans=cfg.frozen.inventory(next(attachment.glob('附件3*/墙体')))
    ch=json.loads((cfg.HERE/'路径冻结选择.json').read_text());length=ch['length'];mix=ch['mix']
    y=cfg.GRID_Y
    rear=abs(y-lines[1][0])<=10
    rival=(y>=115)&(y<=242)&(abs(y-lines[1][0])>=22)
    records=[]
    for row in range(1,9):
        s,a=cfg.frozen.front_end(scans,model,row,cfg.TEST)
        c=cfg.frozen.components(cfg.frozen.parts(s,a,.25,True),cfg.TEST)
        base=cfg.frozen.render(c,cfg.frozen.BASE)
        wide=cfg.frozen.components(cfg.frozen.parts(s,a,.8),cfg.TEST)[0]
        ref=cfg.frozen.render(c,cfg.frozen.SOFT_DAX)
        orig=(ref*gain).mean(axis=0)
        baseline=cfg.measure(ref,base,wide,ref,lines,gain)
        for name,opened in [('horizontal',opening(ref,length)),('rotated',opening(ref.T,length).T)]:
            image=(1-mix)*ref+mix*opened
            profile=(image*gain).mean(axis=0)
            m=cfg.measure(image,base,wide,ref,lines,gain)
            delta_rear=20*np.log10(profile[rear].max()/orig[rear].max())
            delta_rival=20*np.log10(profile[rival].max()/orig[rival].max())
            change=m['rear_rival_db']-baseline['rear_rival_db']
            assert abs(delta_rear-delta_rival-change)<1e-5
            records.append(dict(row=row,method=name,DAX_db=baseline['rear_rival_db'],new_db=m['rear_rival_db'],
                delta_db=change,rear_peak_change_db=delta_rear,rival_peak_change_db=delta_rival,
                original_front_cols=baseline['front_cols'],front_cols=m['front_cols'],original_rear_cols=baseline['rear_cols'],
                rear_cols=m['rear_cols'],dax_front_overlap=m['dax_front_overlap'],dax_rear_overlap=m['dax_rear_overlap'],
                deterministic_cover_pass=m['strict_cover'],middle_rear_cols=m['middle_rear_cols']))
        print(row,round(records[-2]['delta_db'],3),records[-2]['deterministic_cover_pass'],flush=True)
    cfg.write('路径全行外推.csv',records)

if __name__=='__main__':
    main()
