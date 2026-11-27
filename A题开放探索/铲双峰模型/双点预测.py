"""Joint out-of-view and out-of-height waveform comparison, with matched empirical residual controls."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / '竖直反射模型'))
import 比较 as common

MODELS = ('point', 'vertical', 'horizontal')
VIEWS = np.array_split(np.arange(27), 3)
VIEW_NAMES = ('left', 'middle', 'right')
XY = (96., 79.)
INNER = np.flatnonzero((common.RX // 8 > 0) & (common.RX // 8 < 7))
TOP = np.flatnonzero(common.RX // 8 == 0)
BOTTOM = np.flatnonzero(common.RX // 8 == 7)
OUTER = np.r_[TOP, BOTTOM]


def geometry(model, p):
    if model == 'point':
        return [p]
    if model == 'vertical':
        x, y, low, high = p
        return [(x, y, high), (x, y, low)]
    x, y, z, span = p
    return [(x - span / 2, y, z), (x + span / 2, y, z)]


def columns(win, model, p):
    return np.concatenate([win.columns(g) for g in geometry(model, p)], axis=-1)


def profile(win, target, norm, model, p):
    a = win.contrast(columns(win, model, p)).reshape(len(target), -1)
    weights = np.linalg.lstsq(a, target, rcond=None)[0]
    residual = target - a @ weights
    return float(np.vdot(residual, residual).real / norm), weights


def fit(win, data, model):
    bounds = [(87.,105.), (71.,87.)]
    if model == 'point':
        tails = [[28.], [45.], [55.]]
        bounds += [(20.,65.)]
        steps = [1.1,1.1,2.]
    elif model == 'vertical':
        tails = [[25.,49.], [30.,53.], [34.,48.]]
        bounds += [(20.,36.5), (46.5,58.)]
        steps = [1.1,1.1,2.,2.]
    else:
        tails = [[35.,15.], [45.,23.], [52.,32.]]
        bounds += [(20.,65.), (10.,38.)]
        steps = [1.1,1.1,2.,2.]
    v = data.ravel()
    norm = np.vdot(v,v).real
    def objective(p):
        return profile(win,v,norm,model,p)[0]
    candidates = [(objective([x,y,*tail]), [x,y,*tail]) for x,y in
                  [(96.,79.),(93.,76.),(99.,76.),(93.,82.),(99.,82.)] for tail in tails]
    local = []
    for _, start in sorted(candidates)[:2]:
        start = np.array(start)
        opt = minimize(objective, start, method='Nelder-Mead', bounds=bounds,
                       options={'initial_simplex':np.vstack([start,start+np.diag(steps)]),
                                'maxiter':190,'xatol':.035,'fatol':1.e-6})
        local.append(opt)
    best = min(local, key=lambda opt:opt.fun)
    loss, coeff = profile(win,v,norm,model,best.x)
    return best.x, coeff, loss, int(best.nit)


def render(tx, model, p, coeff):
    win = common.Window(tx, np.arange(len(common.RX)), XY)
    raw = np.zeros((len(tx),len(common.RX),common.N),complex)
    raw[:,:,win.bins] = columns(win,model,p) @ coeff
    return raw


def empirical_noise(real, single_prediction, rng):
    residual = real - single_prediction
    scrambled = np.zeros_like(residual)
    for stations in VIEWS:
        r = residual[stations] - residual[stations].mean(axis=0, keepdims=True)
        # No fixed point of this permutation; a common per-scan phase preserves the
        # waveform shape and relative simultaneous receiver phases within a packet.
        perm = np.roll(np.arange(len(stations)), rng.integers(2,8))
        phase = np.exp(2j*np.pi*rng.uniform(size=len(stations)))
        scrambled[stations] = r[perm] * phase[:,None,None]
    return scrambled


def power(tx, raw, stations, ids):
    _, v = common.part(tx, raw, stations, ids, XY)
    return np.vdot(v.ravel(),v.ravel()).real


def matching_noise(tx, real, single_prediction, noise, truth, fold, case, ratios):
    out = truth.copy()
    for view, stations in enumerate(VIEWS):
        for group, receivers in [('inner',INNER), ('top',TOP), ('bottom',BOTTOM)]:
            signal = power(tx,single_prediction,stations,receivers)
            unexplained = power(tx,real-single_prediction,stations,receivers)
            target_ratio = signal / unexplained
            pure = power(tx,truth,stations,receivers)
            disturbance = power(tx,noise,stations,receivers)
            factor = np.sqrt(pure / (target_ratio * disturbance))
            arr = np.ix_(stations,receivers,np.arange(common.N))
            out[arr] += factor * noise[arr]
            ratios.append(dict(held_view=fold, view=VIEW_NAMES[view], group=group,
                               case=case,real_signal_to_residual_db=10*np.log10(target_ratio),
                               synthetic_signal_to_disturbance_db=10*np.log10(pure/(disturbance*factor**2))))
    return out


def write(name, rows):
    with (HERE/name).open('w',newline='') as handle:
        w=csv.DictWriter(handle,rows[0]);w.writeheader();w.writerows(rows)


def main():
    attach = next((ROOT / '竞赛题目').glob('A*/附件'))
    calib = ROOT / 'A题实跑/问题一/结果/改进验证/calibration_model.npz'
    raw,tx,inventory=common.read_scene(attach,dict(np.load(calib)),'metal')
    real=np.fft.ifft(raw,axis=-1)
    freq_shape=np.array([.9+.1j,1.2-.2j,.75+.15j])
    two_coef=np.r_[freq_shape,.7*np.exp(.6j)*freq_shape]
    synthetic={ 'point': render(tx,'point',[96.,79.,48.],freq_shape),
                'vertical':render(tx,'vertical',[96.,79.,28.,48.],two_coef),
                'horizontal':render(tx,'horizontal',[96.,79.,48.,20.],two_coef)}
    scores, fits, ratios=[],[],[]
    for fold, te in enumerate(VIEWS):
        name=VIEW_NAMES[fold]
        tr=np.setdiff1d(np.arange(len(tx)),te)
        w,data=common.part(tx,real,tr,INNER,XY)
        empirical_single=fit(w,data,'point')
        single_prediction=render(tx,'point',empirical_single[0],empirical_single[1])
        noise=empirical_noise(real,single_prediction,np.random.default_rng(20261126+fold))
        cases={'real':real}
        for kind,truth in synthetic.items():
            cases['synthetic_'+kind]=matching_noise(tx,real,single_prediction,noise,truth,name,kind,ratios)
        for case, observed in cases.items():
            win,data=common.part(tx,observed,tr,INNER,XY)
            for model in MODELS:
                if case=='real' and model=='point':
                    p,coef,loss,nit=empirical_single
                else:
                    p,coef,loss,nit=fit(win,data,model)
                fits.append(dict(held_view=name,case=case,model=model,geometry=json.dumps(p.tolist()),
                                 points=json.dumps(np.asarray(geometry(model,p)).tolist()),
                                 coeff=json.dumps([[float(z.real),float(z.imag)] for z in coef]),
                                 train_nmse=loss, optimizer_iterations=nit))
                for group, ids in [('inner',INNER),('outer',OUTER)]:
                    testwin,y=common.part(tx,observed,te,ids,XY)
                    pred=testwin.contrast(columns(testwin,model,p)) @ coef
                    e,den=abs(y-pred)**2,abs(y)**2
                    groups=[(group,e,den)]
                    if group=='outer':
                        for row in (1,8):
                            use=(common.RX[ids]//8+1)==row
                            groups.append((f'row{row}',e[:,use],den[:,use]))
                    for g,err,eng in groups:
                        scores.append(dict(held_view=name,case=case,model=model,group=g,
                                    nmse=err.sum()/eng.sum(),error_energy=err.sum(),observed_energy=eng.sum()))
                print(name,case,model,round(loss,4),round(scores[-3]['nmse'],4),flush=True)
        write('波形评分.csv',scores);write('训练拟合.csv',fits);write('匹配扰动.csv',ratios)
    (HERE/'输入指纹.json').write_text(json.dumps(dict(
        calibration=hashlib.sha256(calib.read_bytes()).hexdigest(),
        sorted_input_digest=hashlib.sha256(''.join(r['sha256'] for r in inventory).encode()).hexdigest(),
        file_count=len(inventory), code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        common_sha256=hashlib.sha256(Path(common.__file__).read_bytes()).hexdigest()),indent=2)+'\n')

if __name__=='__main__':
    main()
