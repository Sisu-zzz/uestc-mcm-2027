"""An adaptive negative control specified after all folds selected the nearest two heights."""
import csv
import json

import numpy as np
from scipy.optimize import minimize

import 双点预测 as d


def design(win, p):
    dz = np.array([0., 0., .5])
    derivative = (win.columns(p+dz) - win.columns(p-dz)) / (2*dz[-1])
    return np.concatenate((win.columns(p), derivative), axis=-1)


def fit(win, obs):
    v = obs.ravel()
    norm = np.vdot(v,v).real
    def evaluate(p):
        a=win.contrast(design(win,np.asarray(p))).reshape(len(v),6)
        c=np.linalg.lstsq(a,v,rcond=None)[0]
        r=v-a@c
        return np.vdot(r,r).real/norm,c
    starts=[[x,y,z] for x,y in ((96,79),(93,76),(99,76),(93,82),(99,82)) for z in (28.,41.5,55.)]
    best=[]
    for _,v0 in sorted((evaluate(p)[0],p) for p in starts)[:2]:
        p0=np.asarray(v0)
        sol=minimize(lambda p:evaluate(p)[0],p0,method='Nelder-Mead',bounds=[(87.,105.),(71.,87.),(20.,65.)],
                     options={'initial_simplex':np.vstack([p0,p0+np.diag([1.1,1.1,2.])]),
                              'maxiter':190,'xatol':.035,'fatol':1e-6})
        best.append(sol)
    p=min(best,key=lambda s:s.fun).x
    loss,coef=evaluate(p)
    return p,coef,loss


def main():
    fits=list(csv.DictReader((d.HERE/'训练拟合.csv').open()))
    attach=next((d.ROOT/'竞赛题目').glob('A*/附件'))
    calib=d.ROOT/'A题实跑/问题一/结果/改进验证/calibration_model.npz'
    raw,tx,_=d.common.read_scene(attach,dict(np.load(calib)),'metal')
    real=np.fft.ifft(raw,axis=-1)
    spec=np.array([.9+.1j,1.2-.2j,.75+.15j]); duo=np.r_[spec,.7*np.exp(.6j)*spec]
    truth={'point':d.render(tx,'point',[96.,79.,48.],spec),
           'vertical':d.render(tx,'vertical',[96.,79.,28.,48.],duo),
           'horizontal':d.render(tx,'horizontal',[96.,79.,48.,20.],duo)}
    result=[]
    for k, te in enumerate(d.VIEWS):
        view=d.VIEW_NAMES[k]
        tr=np.setdiff1d(np.arange(len(tx)),te)
        r=next(r for r in fits if r['case']=='real' and r['held_view']==view and r['model']=='point')
        c=np.array([complex(re,im) for re,im in json.loads(r['coeff'])]); p=json.loads(r['geometry'])
        single=d.render(tx,'point',p,c)
        n=d.empirical_noise(real,single,np.random.default_rng(20261126+k))
        cases={'real':real}
        for kind,t in truth.items():
            cases['synthetic_'+kind]=d.matching_noise(tx,real,single,n,t,view,kind,[])
        for name,data in cases.items():
            win,obs=d.common.part(tx,data,tr,d.INNER,d.XY)
            pos,coef,loss=fit(win,obs)
            w,y=d.common.part(tx,data,te,d.OUTER,d.XY)
            pred=w.contrast(design(w,pos)) @ coef
            err=np.sum(abs(pred-y)**2)/np.sum(abs(y)**2)
            result.append(dict(held_view=view,case=name,z_cm=pos[2],train_nmse=loss,outer_nmse=err))
            print(view,name,round(pos[2],3),round(err,5),flush=True)
    d.write('导数对照.csv',result)

if __name__=='__main__':
    main()
