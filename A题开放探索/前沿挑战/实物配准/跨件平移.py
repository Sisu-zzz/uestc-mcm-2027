"""Learn a shared nominal-map shift from two calibration objects and transfer to the third."""
import gc
import numpy as np
import 配准诊断 as reg


def main():
    train={}; hold={}
    axis=reg.QUARTERS; zero=int(np.where(axis==0)[0][0])
    for case,nt in reg.em.CASES.items():
        truth=np.load(reg.em.BASE/f'data/test/IF/{case}/epsilon_gt.npy')[0].astype(float)-1
        data,q=reg.em.load_matrices(case);obs=reg.em.as_complex(data,'E_s',0)
        exact=reg.fields(data,q,truth); del data;gc.collect()
        grid=reg.interp(reg.AXIS,exact,axis,3)
        cal=np.arange(len(obs))%4!=0; alpha=reg.fit_gain(grid,obs,cal)
        diff=grid*alpha[...,None,:]-obs
        def scores(ids):
            return np.sum(abs(diff[...,ids,:])**2,axis=(-2,-1))/np.sum(abs(obs[ids])**2)
        train[case]=scores(cal);hold[case]=scores(~cal)
    rows=[]
    for case,obj in hold.items():
        others=[k for k in train if k!=case]
        pooled=(train[others[0]]+train[others[1]])/2
        ix=min(np.ndindex(pooled.shape),key=lambda k:(pooled[k],axis[k[0]]**2+axis[k[1]]**2))
        rows.append(dict(held_case=case,training_cases='+'.join(others),dx_grid=axis[ix[0]],dy_grid=axis[ix[1]],
                         zero_hold=np.sqrt(obj[zero,zero]),transfer_hold=np.sqrt(obj[ix]),
                         reduction_pct=100*(1-np.sqrt(obj[ix]/obj[zero,zero]))))
    reg.write('跨件整移评分.csv',rows);print(rows,flush=True)

if __name__=='__main__':
    main()
