"""One preregistered magnitude-compounded candidate. The inference stage reads no landmarks."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'A题实跑/问题三/代码'))
from scene import F, BAND, read_scene, remove_stationary, split_ids
from volume import focus, make_maps
from metal import PointModel, peaks


def write(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)


def refine(models,ids,seed,lo,hi):
    limits=np.array([4.,4.,6.]);initial=np.array([.65,.65,.75])
    bounds=list(zip(np.maximum(seed-limits,lo),np.minimum(seed+limits,hi)))
    # Each subband has its own unknown scattering phase; spatial aperture weights are unchanged.
    def cost(p):return -sum(model.weighted(p,ids) for model in models)
    result=minimize(cost,seed,method='Nelder-Mead',bounds=bounds,options={
        'initial_simplex':np.vstack([seed,seed+np.diag(initial)]),'xatol':.015,'fatol':.001,'maxiter':180})
    return result.x


def scan(spec,tx,world0,groups,axis_x,domains,bins):
    axes,base_parts=focus(spec,tx,.8,axes_x=axis_x)
    base={g:make_maps(base_parts,folds) for g,(folds,ids) in groups.items()}
    del base_parts
    masks=[np.isin(np.arange(spec.shape[-1]),band) for band in bins]
    models=[PointModel(spec*mask,tx) for mask in masks]
    full_model=PointModel(spec,tx)
    # Directly recombine per-band complex maps to catch an unintended carrier or conjugation change.
    band_images={k:[] for k in groups};combine={k:np.zeros(base[k]['das'].shape,'complex64') for k in groups}
    for mask in masks:
        _,part=focus(spec*mask,tx,.8,axes_x=axis_x)
        for k,(folds,ids) in groups.items():
            ix=np.ix_(folds,[0,1]);w=part[2][ix].sum(axis=(0,1));a=part[0][ix].sum(axis=(0,1))
            c=a/np.maximum(w,1e-12);band_images[k].append(abs(c));combine[k]+=c
        del part
    predictions=[];checks=[]
    for k,(folds,ids) in groups.items():
        real=base[k]; soft_factor=np.divide(real['soft'],real['das'],out=np.full_like(real['das'],.25),where=real['das']>0)
        scale=float(real['das'].max());identity=np.max(abs(abs(combine[k])-real['das']))/scale
        assert identity<3e-6, (k,identity)
        checks.append(dict(window=k,max_relative_band_sum_error=float(identity)))
        candidate=np.sum(band_images[k],axis=0)*soft_factor
        for domain in domains:
            keep=((axis_x+world0>=0)&(axis_x+world0<=130)) if domain=='task' else np.ones(len(axis_x),bool)
            ax=(axis_x[keep],axes[1],axes[2]);low=np.array([a[0] for a in ax]);high=np.array([a[-1] for a in ax])
            for method,im,mods in [('published_soft',real['soft'],[full_model]),('magnitude_compound',candidate,models)]:
                for rank,(value,seed) in enumerate(peaks(im[keep],ax,count=8),1):
                    p=refine(mods,ids,seed,low,high)
                    predictions.append(dict(window=k,domain=domain,method=method,rank=rank,grid_world_x=seed[0]+world0,
                        grid_y=seed[1],grid_z=seed[2],world_x=p[0]+world0,y=p[1],z=p[2],amplitude=value))
        print(k,round(float(identity),9),flush=True)
    return predictions,checks


def main():
    attach=next((ROOT/'竞赛题目').glob('A*/附件'));cal=ROOT/'A题实跑/问题一/结果/改进验证/calibration_model.npz'
    with np.load(cal) as f:raw,tx,inventory=read_scene(attach,dict(f),'metal')
    tr,te=split_ids(len(tx)); allids=np.arange(len(tx));bins=np.array_split(np.flatnonzero(BAND),3)
    prepped=remove_stationary(raw,tr)
    rows,checks=scan(prepped,tx,0,{'train18':([0,1],tr),'holdout9':([2],te),'all27':([0,1,2],allids)},
        np.arange(0,130.1,2.5),['task'],bins)
    for k,ids in zip(('left9','middle9','right9'),np.array_split(allids,3)):
        use=np.arange(len(ids));local=remove_stationary(raw[ids],use)
        extra,chk=scan(local,tx[ids]-tx[ids[0]],tx[ids[0]],{k:([0,1,2],use)},np.arange(-130,130.1,2.5),['task','wide'],bins)
        rows.extend(extra);checks.extend(chk)
    write('封存全域峰表.csv',rows);write('复数子带重合核对.csv',checks)
    meta=dict(n_raw_rows=len(inventory),input_digest=hashlib.sha256(''.join(r['sha256'] for r in inventory).encode()).hexdigest(),
              calibration=hashlib.sha256(cal.read_bytes()).hexdigest(),band_digital_bins=[b.tolist() for b in bins],
              freq_GHz_rf_ranges=[sorted((4*(1-F[b[0]]),4*(1-F[b[-1]]))) for b in bins],
              train_stations=(tr+1).tolist(), held_stations=(te+1).tolist(), angle_stations=[(i+1).tolist() for i in np.array_split(allids,3)])
    (HERE/'输入与分组.json').write_text(json.dumps(meta,indent=2)+'\n')
    files=['封存全域峰表.csv','输入与分组.json','复数子带重合核对.csv']
    (HERE/'预测封存.sha256').write_text(''.join(f'{hashlib.sha256((HERE/f).read_bytes()).hexdigest()}  {f}\n' for f in files))

if __name__=='__main__':main()
