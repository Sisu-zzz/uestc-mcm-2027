"""Rigid translation diagnostic for known Fresnel reference maps."""
import csv
import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import make_interp_spline

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'物理修正'))
import 物理修正 as em

AXIS=np.arange(-2,3)
QUARTERS=np.arange(-8,9)/4


def write(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)


def translated(contrast,dx,dy):
    moved=np.zeros_like(contrast)
    rows,cols=np.nonzero(contrast)
    assert (rows-dy).min()>=0 and (rows-dy).max()<64
    assert (cols+dx).min()>=0 and (cols+dx).max()<64
    moved[rows-dy,cols+dx]=contrast[rows,cols]
    return moved


def forward(data,q,image):
    flat=image.ravel(order='F');ids=np.flatnonzero(abs(flat)>1e-12)
    fw=em.Forward(data,q,ids)
    return fw.solve(flat[ids])[0]


def interp(grid_from,field,grid_to,degree):
    v=make_interp_spline(grid_from,field,k=degree,axis=0)(grid_to)
    return make_interp_spline(grid_from,v,k=degree,axis=1)(grid_to)


def fields(data,q,image):
    return np.stack([[forward(data,q,translated(image,dx,dy)) for dy in AXIS] for dx in AXIS])


def fit_gain(field,observed,cal):
    f=field[...,cal,:]
    return (f.conj()*observed[cal]).sum(axis=-2)/np.maximum((abs(f)**2).sum(axis=-2),1e-60)


def evaluate(grid,axis,observed,case,method,known,rows):
    nr,nt=observed.shape
    calibration=np.arange(nr)%4!=0
    test=~calibration
    assert calibration.sum()==180 and test.sum()==61
    gain=fit_gain(grid,observed,calibration)
    diff=grid*gain[...,None,:]-observed
    raw=grid-observed
    zero=int(np.flatnonzero(axis==0)[0]); total=np.zeros(5); chosen=[]
    for parity in (0,1):
        tr=np.arange(nt)%2==parity; te=~tr
        rx=diff[...,calibration,:][...,tr]
        energy=np.sum(abs(rx)**2,axis=(-2,-1))
        ij=min(np.ndindex(energy.shape),key=lambda k:(energy[k],axis[k[0]]**2+axis[k[1]]**2))
        dx,dy=axis[ij[0]],axis[ij[1]];chosen.append((float(dx),float(dy)))
        if known is not None: assert (dx,dy)==known,(case,method,known,(dx,dy))
        def sq(a):return np.sum(abs(a[test][:,te])**2)
        values=np.array([sq(observed),sq(diff[zero,zero]),sq(diff[ij]),sq(raw[zero,zero]),sq(raw[ij])])
        total+=values
        rows.append(dict(case=case,method=method,scenario='real' if known is None else str(known),
               selection_tx_parity=parity,dx_grid=dx,dy_grid=dy,
               training_res=np.sqrt(energy[ij]/np.sum(abs(observed[calibration][:,tr])**2)),
               zero_hold=np.sqrt(values[1]/values[0]),shift_hold=np.sqrt(values[2]/values[0]),
               raw_zero=np.sqrt(values[3]/values[0]),raw_shift=np.sqrt(values[4]/values[0])))
    return np.sqrt(total[1:]/total[0]),chosen


def main():
    records=[];summary=[];controls=[];checks=[];files={}
    prior=list(csv.DictReader((em.HERE/'事后正演失配.csv').open()))
    rng=np.random.default_rng(2601126)
    for case,nt in em.CASES.items():
        source=em.BASE/f'data/test/IF/{case}/epsilon_gt.npy'
        truth=np.load(source)[0].astype(float)-1
        x=np.load(source.parent/'x_dom.npy');y=np.load(source.parent/'y_dom.npy')
        step=float(x[0,1]-x[0,0]);assert step>0 and np.isclose(step,y[0,0]-y[1,0])
        files[case]=hashlib.sha256(source.read_bytes()).hexdigest()
        data,q=em.load_matrices(case);observed=em.as_complex(data,'E_s',0)
        exact=fields(data,q,truth)
        del data;gc.collect()
        for dx,dy in [(0,0),(1,0),(0,-1)]:
            pure=exact[dx+2,dy+2]*((.9+.2*rng.random(nt))*np.exp(1j*rng.uniform(-1,1,nt)))
            noise=rng.normal(size=pure.shape)+1j*rng.normal(size=pure.shape)
            noise*=np.linalg.norm(pure)/(np.linalg.norm(noise)*10**(30/20))
            evaluate(exact,AXIS,pure+noise,case,'exact',(dx,dy),controls)
        # Test interpolation away from the nodes retained in this intermediate coarsening.
        coarse=interp(AXIS[::2],exact[::2,::2],AXIS,2);errs=[]
        for i,j in np.ndindex((5,5)):
            if i%2 or j%2:
                err=np.linalg.norm(coarse[i,j]-exact[i,j])/np.linalg.norm(exact[i,j]);errs.append(err)
                checks.append(dict(case=case,dx=AXIS[i],dy=AXIS[j],relative_error=err))
        fine=interp(AXIS,exact,QUARTERS,3)
        assert np.max(abs(fine[::4,::4]-exact))/np.max(abs(exact))<1e-12
        for method,grid,axis,usable in [('exact',exact,AXIS,True),('spline',fine,QUARTERS,max(errs)<.01)]:
            vals,shifts=evaluate(grid,axis,observed,case,method,None,records)
            baseline=float(next(r['gain_hold_res'] for r in prior if r['case']==case and r['variant']=='benchmark_reference'))
            developed=float(next(r['gain_hold_res'] for r in prior if r['case']==case and r['variant']=='selected'))
            assert abs(vals[0]-baseline)<5e-8
            summary.append(dict(case=case,angles=nt,method=method,valid=int(usable),grid_spacing_mm=step*1000,
                   even_tx_fit_dx=shifts[0][0],even_tx_fit_dy=shifts[0][1],odd_tx_fit_dx=shifts[1][0],odd_tx_fit_dy=shifts[1][1],
                   zero_res=vals[0],shift_res=vals[1],shift_gain_abs=vals[0]-vals[1],shift_gain_pct=100*(1-vals[1]/vals[0]),
                   prior_iterate_res=developed,remaining_gap=vals[1]-developed,raw_zero=vals[2],raw_shift=vals[3],max_coarse_error=max(errs)))
        print(case,[(r['method'],r['valid'],round(r['shift_res'],5),r['even_tx_fit_dx'],r['even_tx_fit_dy'],r['odd_tx_fit_dx'],r['odd_tx_fit_dy']) for r in summary[-2:]],max(errs),flush=True)
        write('实测逐折.csv',records);write('试件汇总.csv',summary)
        write('合成真值核对.csv',controls);write('独立整格插值检查.csv',checks)
        del fine,exact;gc.collect()
    (HERE/'来源指纹.json').write_text(json.dumps(files,indent=2)+'\n')

if __name__=='__main__':
    main()
