"""Grayscale max-min opening over all x-monotone Lipschitz paths of fixed length."""
import argparse
import json
import numpy as np
from scipy.ndimage import maximum_filter1d
import 最小方差 as setup

LENGTHS=(9,17,33)
BLENDS=(.5,1.)


def ending_paths(image,length):
    layers=[image]
    for _ in range(1,length):
        previous=layers[-1]
        extended=np.zeros_like(image)
        neighbors=maximum_filter1d(previous[:-1],3,axis=1,mode='constant',cval=0)
        extended[1:]=np.minimum(image[1:],neighbors)
        layers.append(extended)
    return layers


def opening(image,length):
    forward=ending_paths(image,length)
    backward=ending_paths(image[::-1],length)
    opened=np.zeros_like(image)
    for a,b in zip(forward,backward[::-1]):
        np.maximum(opened,np.minimum(a,b[::-1]),out=opened)
    assert (opened<=image).all()
    return opened


def checks():
    test=np.zeros((42,42));test[1:14,5]=3;test[16:31,5]=3;test[15,29]=10
    out=opening(test,9);rot=opening(test.T,9).T
    assert (out[1:14,5]==3).all() and (out[16:31,5]==3).all()
    assert out[14,5]==0 and out[15,5]==0 and out[15,29]==0 and rot.max()==0
    assert np.array_equal(opening(out,9),out)


def main(stage):
    checks()
    summary=json.loads((setup.MAIN/'问题二/结果/summary.json').read_text())
    lines=[(summary[k]['y_at_60_cm'],summary[k]['slope']) for k in ('front','rear')]
    gain=setup.frozen.gain_curve(summary['gain_fit']['exponent'],summary['gain_fit']['min_calibration_cm'])
    model=dict(np.load(setup.MAIN/'问题一/结果/改进验证/calibration_model.npz'))
    attachment=next((setup.ROOT/'竞赛题目').glob('A*/附件'))
    scans=setup.frozen.inventory(next(attachment.glob('附件3*/墙体')))
    selection=setup.HERE/'路径冻结选择.json'
    if stage=='train':
        rows_to_rate=(2,); read_ids=setup.TRAIN
        groups=[(i+1,setup.TRAIN[i::2]) for i in (0,1)]
        configs=[(length,mix) for length in LENGTHS for mix in BLENDS]
    else:
        choice=json.loads(selection.read_text());rows_to_rate=(2,6);read_ids=setup.TEST
        groups=[('test',setup.TEST)];configs=[(choice['length'],choice['mix'])]
    scores=[]; maps={}
    for row in rows_to_rate:
        spec,ant=setup.frozen.front_end(scans,model,row,read_ids)
        narrow=setup.frozen.parts(spec,ant,.25,True)
        broad=setup.frozen.parts(spec,ant,.8)
        for group,ids in groups:
            c=setup.frozen.components(narrow,ids)
            ref=setup.frozen.render(c,setup.frozen.SOFT_DAX)
            base=setup.frozen.render(c,setup.frozen.BASE)
            wide=setup.frozen.components(broad,ids)[0]
            candidates=[('DAX',ref)]
            for length in sorted(set(k for k,_ in configs)):
                opened=opening(ref,length)
                for _,mix in (p for p in configs if p[0]==length):
                    candidates.append((f'{length}/{mix:g}',(1-mix)*ref+mix*opened))
                    if stage=='test':
                        wrong=opening(ref.T,length).T
                        candidates.append((f'{length}/{mix:g}/rot90',(1-mix)*ref+mix*wrong))
            for name,image in candidates:
                result=setup.measure(image,base,wide,ref,lines,gain)
                scores.append(dict(row=row,group=group,name=name,**result))
                if stage=='test':
                    maps[f'row{row}_{name}']=image*gain
                    print(row,name,round(result['rear_rival_db'],5),result['front_cols'],result['rear_cols'],flush=True)
    if stage=='train':
        setup.write('路径建模评分.csv',scores)
        base=[r['rear_rival_db'] for r in scores if r['name']=='DAX']; opts=[]
        for length,mix in configs:
            selected=[r for r in scores if r['name']==f'{length}/{mix:g}']
            gain=float(np.mean([r['rear_rival_db'] for r in selected])-np.mean(base))
            opts.append(dict(length=length,mix=mix,pass_both=all(r['strict_cover'] for r in selected),avg_improvement=gain))
        valid=[p for p in opts if p['pass_both'] and p['avg_improvement']>0]; best=max(valid or opts,key=lambda p:p['avg_improvement'])
        best['status']='eligible' if valid else 'diagnostic_only';selection.write_text(json.dumps(best,indent=2)+'\n');print(best)
    else:
        setup.write('路径冻结留出.csv',scores)
        np.savez_compressed(setup.HERE/'路径留出图.npz',x=setup.GRID_X,y=setup.GRID_Y,**maps)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['train','test']);main(parser.parse_args().stage)
