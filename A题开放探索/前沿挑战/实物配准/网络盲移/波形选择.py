"""Use the measured fields, not the nominal reference images, to select a rigid shift."""
import csv
import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import fft,linalg

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'物理修正'))
import 物理修正 as em
AXIS=np.arange(-2,3)


def write(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)


def move(x,dx,dy):
    result=np.zeros_like(x)
    r,c=np.indices(x.shape);rr=r-dy;cc=c+dx
    keep=(rr>=0)&(rr<64)&(cc>=0)&(cc<64)
    result[rr[keep],cc[keep]]=x[keep]
    return result


class Field:
    def __init__(self,data,q):
        self.q=q; self.ei=em.as_complex(data,'E_inc',slice(None))
        self.receive=em.as_complex(data,'R_mat',slice(None))
        d=np.arange(-63,64);dr,dc=np.meshgrid(d,d,indexing='ij')
        target=np.maximum(dr,0)+64*np.maximum(dc,0)
        source=np.maximum(-dr,0)+64*np.maximum(-dc,0)
        self.kernel=np.zeros((128,128),complex)
        self.kernel[dr%128,dc%128]=em.as_complex(data,'Phi_mat',(target,source))
        self.kernel_fft=fft.fftn(self.kernel)
        # Every element of the original published matrix is checked for equality
        # to the proposed convolution, not just its behavior on a few test vectors.
        ids=np.arange(4096);den=0.;err=0.;mx=0.;scale=0.
        for first in range(0,4096,64):
            block=ids[first:first+64]
            r=(block[:,None]%64-ids[None,:]%64)%128
            c=(block[:,None]//64-ids[None,:]//64)%128
            published=em.as_complex(data,'Phi_mat',(slice(first,first+64),slice(None)))
            delta=published-self.kernel[r,c]
            den+=np.sum(abs(published)**2);err+=np.sum(abs(delta)**2)
            mx=max(mx,abs(delta).max());scale=max(scale,abs(published).max())
        self.matrix_error=float(np.sqrt(err/den));self.matrix_max_error=float(mx/scale)
        assert self.matrix_error<1e-6 and self.matrix_max_error<1e-5,(self.matrix_error,self.matrix_max_error)
        self.cache={}

    def scatter(self,j):
        arr=j.reshape((64,64,-1),order='F')
        spec=fft.fftn(arr,s=(128,128),axes=(0,1))
        wave=fft.ifftn(spec*self.kernel_fft[...,None],axes=(0,1))[:64,:64]
        return wave.reshape((4096,-1),order='F')

    def solve(self,x):
        c=x.ravel(order='F'); ids=np.flatnonzero(abs(c)>.1)
        # Used only as a preconditioner. Weak and signed contrasts stay in each
        # full-domain residual and in the converged field.
        row=ids%64;col=ids//64;dr=row-row[0];dc=col-col[0]
        key=(dr.tobytes(),dc.tobytes(),c[ids].tobytes())
        if key not in self.cache:
            mat=-self.q*c[ids,None]*self.kernel[(dr[:,None]-dr)%128,(dc[:,None]-dc)%128]
            mat[np.diag_indices(len(ids))]+=1
            self.cache[key]=linalg.lu_factor(mat,check_finite=False)
        lu=self.cache[key]
        rhs=self.q*c[:,None]*self.ei;j=np.zeros_like(rhs)
        for k in range(100):
            residual=rhs-j+self.q*c[:,None]*self.scatter(j)
            rel=np.max(np.linalg.norm(residual,axis=0)/np.linalg.norm(rhs,axis=0))
            if rel<1e-8:break
            residual[ids]=linalg.lu_solve(lu,residual[ids],check_finite=False)
            j+=residual
        else:raise RuntimeError(('did not converge',rel))
        return np.einsum('trp,pt->rt',self.receive,j,optimize=False),float(rel),k


def shift_key(i,table):
    return table[i],i[0]**2+i[1]**2,i


def main():
    sums=[];cv=[];candidate_table=[];seals=[]
    for case,nt in em.CASES.items():
        path=em.OUTPUTS/f'{case}_N{nt}/predictions/batch_000000.npz'
        with np.load(path) as pack:
            original=pack['eps_pred'][0].reshape((64,64),order=str(pack['flatten_order'].item())).astype(float)
        data,q=em.load_matrices(case);obs=em.as_complex(data,'E_s',0)
        fw=Field(data,q); del data;gc.collect()
        cal=np.arange(len(obs))%4!=0;test=~cal; train_energy={};hold_energy={};raw_energy={}
        err_bound=[];iters=[]
        for dx in AXIS:
            for dy in AXIS:
                sh=(int(dx),int(dy)); x=move(original-1,*sh)
                f,relative,niter=fw.solve(x);err_bound.append(relative);iters.append(niter)
                a,res=em.report_residual(f,obs,cal)
                train_energy[sh]=np.sum(abs(res[cal])**2,axis=0)
                hold_energy[sh]=np.sum(abs(res[test])**2,axis=0)
                raw_energy[sh]=np.sum(abs((f-obs)[test])**2,axis=0)
        candidates=[];all_s=list(train_energy)
        for parity in (0,1):
            tr=np.arange(nt)%2==parity; te=~tr
            losses={s:train_energy[s][tr].sum() for s in all_s}
            sh=min(all_s,key=lambda i:shift_key(i,losses)); candidates.append(sh)
            denom=np.sum(abs(obs[test][:,te])**2)
            cv.append(dict(case=case,train_tx_parity=parity,dx=sh[0],dy=sh[1],zero_hold=np.sqrt(hold_energy[0,0][te].sum()/denom),
                proposal_hold=np.sqrt(hold_energy[sh][te].sum()/denom)))
        totals={s:float(v.sum()) for s,v in train_energy.items()}
        for s in all_s:
            candidate_table.append(dict(case=case,dx=s[0],dy=s[1],train_rx_relative=np.sqrt(totals[s]/np.sum(abs(obs[cal])**2))))
        sh=candidates[0] if candidates[0]==candidates[1] else min(set(candidates+[(0,0)]),key=lambda i:shift_key(i,totals))
        x=move(original-1,*sh);out=HERE/f'{case}_sealed.npz';np.savez_compressed(out,baseline=original,selected=x+1)
        seals.append(f'{hashlib.sha256(out.read_bytes()).hexdigest()}  {out.name}')
        denom=np.sum(abs(obs[test])**2)
        crop=np.sqrt(max(0.,np.sum((original-1)**2)-np.sum(x**2))/np.sum((original-1)**2))
        sums.append(dict(case=case,tx=nt,even_dx=candidates[0][0],even_dy=candidates[0][1],odd_dx=candidates[1][0],odd_dy=candidates[1][1],
            final_dx=sh[0],final_dy=sh[1],folds_agree=int(candidates[0]==candidates[1]),zero_hold=np.sqrt(hold_energy[0,0].sum()/denom),
            shifted_hold=np.sqrt(hold_energy[sh].sum()/denom),raw_zero=np.sqrt(raw_energy[0,0].sum()/denom),raw_shift=np.sqrt(raw_energy[sh].sum()/denom),
            cropped_contrast_norm_fraction=crop,published_matrix_relative_error=fw.matrix_error,published_matrix_max_relative_error=fw.matrix_max_error,
            max_equation_residual=max(err_bound),max_iter=max(iters),source_hash=hashlib.sha256(path.read_bytes()).hexdigest()))
        print(case,candidates,sh,sums[-1]['zero_hold'],sums[-1]['shifted_hold'],max(iters),flush=True)
        del fw;gc.collect()
    write('波形选择.csv',sums);write('照射折外推.csv',cv);write('候选定标误差.csv',candidate_table)
    (HERE/'预测封存.sha256').write_text('\n'.join(seals)+'\n')

if __name__=='__main__':main()
