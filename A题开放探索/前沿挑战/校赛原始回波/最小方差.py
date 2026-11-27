"""Cross-station loaded minimum-variance receive beamforming for the measured wall scans."""
import argparse
import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.ndimage import uniform_filter1d

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MAIN = ROOT / 'A题实跑'
sys.path.insert(0, str(MAIN / '墙体与晚到回波复核/代码'))
import wall_contrast as frozen
from profiles import CM, GRID_X, GRID_Y, N, TX_X, UPS, X, Z
from scores import ALL, TRAIN, TEST

LOADS = (.1, 1.)
MIX = (.25, .5, 1.)
WIDTH = .25


def receive_data(spec, ant):
    pulse = fft.ifft(spec, n=N*UPS, axis=-1)*UPS
    x, y = np.meshgrid(GRID_X, GRID_Y, indexing='ij')
    shape=(len(TX_X),len(GRID_X),len(GRID_Y),len(ant))
    val=np.empty(shape,np.complex64); weight=np.empty(shape,np.float32)
    for j, tx in enumerate(TX_X):
        dtx = np.sqrt((x-tx)**2+y**2+Z[ant[0]]**2)
        for k, i in enumerate(ant):
            drx=np.hypot(x-tx-X[i],y)
            lag=(dtx+drx)/CM
            q=lag*UPS; left=q.astype(int); frac=q-left
            stream=pulse[j,k]
            val[j,:,:,k]=((1-frac)*stream[left]+frac*stream[left+1])*np.exp(-2j*np.pi*lag)
            weight[j,:,:,k]=np.exp(-.5*((x-tx-X[i]/2)/(WIDTH*np.maximum(y,18)))**2)
    return val,weight


def smooth(a):
    return uniform_filter1d(a.real,7,axis=1,mode='nearest')+1j*uniform_filter1d(a.imag,7,axis=1,mode='nearest')


def train_mv(data, weights, train, loads):
    n_rx = data.shape[-1]
    result={lam:np.empty(data.shape[1:],np.complex64) for lam in loads}
    for lo in range(0,len(GRID_X),12):
        tile=slice(lo,lo+12)
        sample=data[train,tile].astype(np.complex128)
        station_weights=weights[train,tile].mean(axis=-1).astype(float)
        station_weights/=np.maximum(station_weights.sum(axis=0),1e-30)
        sample*=np.sqrt(station_weights)[...,None]
        cov=smooth(np.einsum('syza,syzb->yzab',sample,sample.conj(),optimize=True))
        scale=np.maximum(np.trace(cov,axis1=-2,axis2=-1).real/n_rx,1e-20)
        for lam in loads:
            loaded=cov+(lam*scale)[...,None,None]*np.eye(n_rx)
            one=np.ones((*cov.shape[:2],n_rx,1),complex)
            inv=np.linalg.solve(loaded,one)[...,0]
            normalized=inv/inv.sum(axis=-1,keepdims=True)
            assert np.max(abs(normalized.sum(axis=-1)-1))<1e-9
            result[lam][tile]=normalized
    return result


def original(scans,calib,row,ids):
    spec,ant=frozen.front_end(scans,calib,row,ids)
    parts=frozen.parts(spec,ant,WIDTH,True)
    wide=frozen.parts(spec,ant,.8)
    val,w=receive_data(spec,ant)
    return parts,wide,val,w


def images(bundle,tr,te,configs,wrong_shift=False):
    parts,wide,val,w=bundle
    c=frozen.components(parts,te)
    amp,cf,corr=c
    ref=frozen.render(c,frozen.SOFT_DAX)
    base=frozen.render(c,frozen.BASE)
    wide=frozen.components(wide,te)[0]
    rx_weight=w[te].sum(axis=0,dtype='f8')
    rx_sum=(val[te]*w[te]).sum(axis=0,dtype='c16')
    rx_mean=rx_sum/np.maximum(rx_weight,1e-18)
    # Start from the exact frozen complex sum, including its rounding convention.
    all_parts=parts[0]
    z0=all_parts[0][te].sum(0)/np.maximum(all_parts[2][te].sum(0),1e-18)
    assert np.max(abs(abs(z0)-amp))/amp.max()<2e-6
    correspondence=np.max(abs(rx_sum.sum(-1)/np.maximum(rx_weight.sum(-1),1e-18)-z0))/amp.max()
    assert correspondence<2e-6
    factors=(.25+.75*np.sqrt(cf))*(.5+.5*np.maximum(corr,.001))
    yield 'DAX',ref,base,wide,ref,float(correspondence)
    mv=train_mv(val,w,tr,sorted(set(lam for lam,mix in configs)))
    for lam,mix in configs:
        for offset in ((0,40) if wrong_shift else (0,)):
            coeff=np.roll(mv[lam],offset,axis=1) if offset else mv[lam]
            z=(coeff.conj()*rx_mean).sum(axis=-1)
            image=abs((1-mix)*z0+mix*z)*factors
            name=f'{lam:g}/{mix:g}'+('/shift40' if offset else '')
            yield name,image,base,wide,ref,float(correspondence)


def measure(image,base,wide,ref,lines,gain):
    b=frozen.support(base,lines); v=frozen.support(wide,lines); r=frozen.support(ref,lines)
    m=frozen.evaluate(image,lines,gain,b,v)
    support=frozen.support(image,lines)
    overlap=[(s & p).sum()/max(1,p.sum()) for s,p in zip(support,r)]
    m.update(dax_front_overlap=float(overlap[0]),dax_rear_overlap=float(overlap[1]),
             strict_cover=int(bool(m['support_pass']) and all(s.sum()>=p.sum() and o>=.9
                                         for s,p,o in zip(support,r,overlap))),
             middle_rear_cols=int(support[1][54:107].sum()))
    return m


def write(name,rows):
    with (HERE/name).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)


def main(stage):
    summary=json.loads((MAIN/'问题二/结果/summary.json').read_text())
    lines=[(summary[k]['y_at_60_cm'],summary[k]['slope']) for k in ('front','rear')]
    gain=frozen.gain_curve(summary['gain_fit']['exponent'],summary['gain_fit']['min_calibration_cm'])
    calib=dict(np.load(MAIN/'问题一/结果/改进验证/calibration_model.npz'))
    attach=next((ROOT/'竞赛题目').glob('A*/附件'));scans=frozen.inventory(next(attach.glob('附件3*/墙体')))
    rows=[];grid=list(itertools.product(LOADS,MIX));choice=HERE/'冻结选择.json'
    if stage=='train':
        bank=original(scans,calib,2,TRAIN)
        for k in range(2):
            tr,te=TRAIN[k::2],TRAIN[1-k::2]
            for name,im,base,wide,ref,dist in images(bank,tr,te,grid):
                rows.append(dict(fold=k+1,name=name,**measure(im,base,wide,ref,lines,gain)))
        write('建模交叉评分.csv',rows)
        ref=[r['rear_rival_db'] for r in rows if r['name']=='DAX'];opts=[]
        for lam,mix in grid:
            name=f'{lam:g}/{mix:g}';rr=[r for r in rows if r['name']==name]
            opts.append(dict(lam=lam,mix=mix,pass_both=all(i['strict_cover'] for i in rr),
                             avg_improvement=float(np.mean([r['rear_rival_db'] for r in rr])-np.mean(ref))))
        passing=[p for p in opts if p['pass_both'] and p['avg_improvement']>0]
        selected=max(passing or opts,key=lambda x:x['avg_improvement'])
        selected['status']='eligible' if passing else 'diagnostic_only'
        choice.write_text(json.dumps(selected,indent=2)+'\n');print(selected);return
    spec=json.loads(choice.read_text());config=[(spec['lam'],spec['mix'])]
    maps={}
    for row in (2,6):
        bank=original(scans,calib,row,ALL)
        for name,im,base,wide,ref,dist in images(bank,TRAIN,TEST,config,True):
            rec=dict(row=row,name=name,receive_relative_max_disagreement=dist,**measure(im,base,wide,ref,lines,gain))
            if row==2 and name=='DAX':
                with np.load(MAIN/'墙体与晚到回波复核/结果/二维主行成像.npz') as archive:
                    assert np.array_equal(im*gain,archive['holdout_half_DAX'])
            rows.append(rec);maps[f'row{row}_{name}']=im*gain
            print(row,name,rec['rear_rival_db'],rec['front_cols'],rec['rear_cols'],rec['strict_cover'])
        del bank
    write('冻结留出评分.csv',rows)
    np.savez_compressed(HERE/'留出图.npz',x=GRID_X,y=GRID_Y,**maps)
    hashes={f'{j+1}/row{r}':hashlib.sha256(scans[j][1][r-1].read_bytes()).hexdigest() for r in (2,6) for j in ALL}
    (HERE/'输入指纹.json').write_text(json.dumps(hashes,indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('train','test'))
    main(parser.parse_args().stage)
