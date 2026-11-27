"""Calibrate on the odd ranging groups and reconstruct stationary contest scenes."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '选题研究' / '试算'))
import a_ranging_probe as base
from a_wall_probe import group_measurements

TX = 27
RX = np.delete(np.arange(64), TX)
REF = 28  # fourth row, fifth element in the row
N = len(base.WINDOW)
FREQ = np.fft.fftfreq(N)
BAND = (FREQ >= .3 / 4) & (FREQ <= 1.7 / 4)
CORE = (FREQ >= .55 / 4) & (FREQ <= 1.45 / 4)
DIST_PER_SAMPLE = base.CM_PER_SAMPLE
ROW, COL = np.indices((8, 8)).reshape(2, -1)
XOFF = -(2 * COL + ROW % 2 - 7) * 3.5
ZRX = 75.5 - 7 * ROW
BASELINE = np.hypot(XOFF, ZRX - 54.5)
GRID_STEP = 2.5


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-12))


def csv_out(path, names, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(names)
        writer.writerows(rows)


def plane_spectra(trace, distance, offsets):
    length = np.hypot(2 * distance, BASELINE)
    physical_delay = length / DIST_PER_SAMPLE
    center = physical_delay + offsets
    # Taper on the calibrated return, excluding most other arrivals.
    delta = base.WINDOW[None, :] - center[:, None]
    gate = .5 * (1 + np.cos(np.pi * np.minimum(abs(delta) / 9., 1.)))
    spec = np.fft.fft(trace * gate, axis=-1)
    steering = np.exp(-2j * np.pi * physical_delay[:, None] * (1 - FREQ))
    return spec * steering * (length / length[REF])[:, None]


def equalizer(spectra):
    ref = spectra[:, REF:REF + 1]
    energy = np.mean(abs(ref[:, :, CORE])**2, axis=-1, keepdims=True)
    cross = np.mean(spectra * ref.conj() / energy, axis=0)
    power = np.mean(abs(ref)**2 / energy, axis=0)
    response = gaussian_filter1d(cross, 1, axis=-1) / np.maximum(gaussian_filter1d(power, 1, axis=-1), 1e-8)
    response[REF] = 1
    # Bound inverse gain to keep weak bins and edge channels well conditioned.
    corr = np.ones_like(response)
    corr[:, BAND] = np.exp(-1j * np.angle(response[:, BAND])) / np.clip(abs(response[:, BAND]), .25, 4)
    corr[TX] = 0
    return response, corr


def calibrate(root, out):
    ranging = next(root.glob('附件2*'))
    empty = sorted((ranging / '空场数据').glob('data*'), key=base.group_id)
    groups = sorted([*ranging.glob('墙体数据/data*'), *ranging.glob('金属板数据/data*')],
                    key=lambda p: (p.parent.name, base.group_id(p)))
    train = [p for p in groups if base.group_id(p) % 2]
    test = [p for p in groups if not base.group_id(p) % 2]
    ref = base.make_reference()
    anchor = base.load_first_packets(empty[0], ref)
    centers = abs(anchor).argmax(axis=-1)

    def aligned(p):
        return base.aligned_window(p, ref, anchor, centers).reshape(64, N)

    bg = np.mean([aligned(p) for p in empty], axis=0)
    raw = {p: aligned(p) for p in groups}
    clean = {p: t - bg for p, t in raw.items()}
    amp = {p: abs(t).reshape(8, 8, N) for p, t in clean.items()}
    offsets = base.fit_offsets(train, amp, BASELINE.reshape(8, 8)).ravel()
    spectra = {p: plane_spectra(clean[p], base.label_cm(p), offsets) for p in groups}
    response, corr = equalizer(np.stack([spectra[p] for p in train]))

    def filtered(w):
        return np.fft.ifft(np.fft.fft(w, axis=-1) * corr, axis=-1)

    cflat = centers.ravel()
    raw_ratio = response * np.exp(-2j*np.pi*(cflat-cflat[REF])[:, None]*FREQ)
    table = []
    delay_rows = []
    for i in RX:
        phase = np.unwrap(np.angle(raw_ratio[i, BAND]))
        ghz = 4 * FREQ[BAND]
        core = (ghz >= .55) & (ghz <= 1.45)
        slope, intercept = np.polyfit(ghz[core], phase[core], 1)
        delay_ns = -slope/(2*np.pi)
        delay_rows.append([ROW[i]+1, COL[i]+1, round(delay_ns, 5)])
        residual = np.angle(np.exp(1j*(phase - slope*ghz)))
        for f, gain, psi, c in zip(ghz, db(abs(raw_ratio[i, BAND])), residual, corr[i, BAND]):
            table.append((ROW[i]+1,COL[i]+1,round(f,6),round(4-f,6),round(delay_ns,5),round(gain,4),
                          round(np.degrees(psi),4),round(c.real,7),round(c.imag,7)))
    csv_out(out/'channel_band.csv', ['row','element','digital_GHz','RF_GHz','relative_delay_ns',
            'relative_gain_dB','residual_phase_deg','window_equalizer_real','window_equalizer_imag'],table)
    csv_out(out/'channel_delays.csv',['row','element','relative_delay_ns'],delay_rows)
    test_rx = RX[RX != REF]
    metrics, results = {}, []
    for name, factors in [('before',np.ones_like(corr)),('after',corr)]:
        phase_errors, gain_errors = [], []
        for p in test:
            value = spectra[p] * factors
            ratio = value[test_rx, :][:,CORE] / value[REF,CORE]
            gain_errors.extend(abs(db(abs(ratio))).ravel())
            phase_errors.extend(abs(np.angle(ratio, deg=True)).ravel())
        metrics[name] = {'median_abs_gain_db':float(np.median(gain_errors)),
                         'median_abs_phase_deg':float(np.median(phase_errors))}
    for p in test:
        distance = base.label_cm(p)
        pred = base.predict(amp[p], BASELINE.reshape(8,8), offsets.reshape(8,8))
        full = filtered(clean[p])
        equal_offsets = np.full((8,8), offsets[REF])
        corrected = base.predict(abs(full).reshape(8,8,N),BASELINE.reshape(8,8),equal_offsets)
        direct = abs(base.WINDOW)<=3
        suppression = np.median(db(np.linalg.norm(clean[p][RX][:,direct],axis=-1) /
                                   np.linalg.norm(raw[p][RX][:,direct],axis=-1)))
        # Fixed labelled reflection gate used only for scoring, not range prediction.
        target = abs(base.WINDOW[None,:] - (np.hypot(2*distance,BASELINE)/DIST_PER_SAMPLE+offsets)[:,None])<=3
        target_change = np.median(db(np.linalg.norm((clean[p]*target)[RX],axis=-1) /
                                     np.maximum(np.linalg.norm((raw[p]*target)[RX],axis=-1),1e-12)))
        results.append([p.parent.name,base.group_id(p),distance,pred,corrected,round(suppression,3),round(target_change,3)])
    csv_out(out/'held_out_ranges.csv',['material','group','label_cm','time_only_cm','equalized_cm',
                                    'direct_window_change_db','target_window_change_db'],results)
    # Held-out channel example: show geometry-corrected spectra and waveforms.
    example = next(p for p in test if p.parent.name.startswith('金属') and base.group_id(p)==2)
    rep = 17
    example_data = spectra[example]
    np.savez_compressed(out/'calibration_example.npz',frequency=4*FREQ[BAND],
                        raw=example_data[[REF,rep]],corrected=(example_data*corr)[[REF,rep]],
                        band=BAND, reference=REF, example=rep)
    metrics['representative_group'] = str(example.relative_to(ranging))
    metrics['range'] = {}
    for name, col in [('time_only',3),('equalized',4)]:
        for material in ('墙体数据','金属板数据','all'):
            subset = [r for r in results if material=='all' or r[0]==material]
            errors = np.array([r[col]-r[2] for r in subset])
            metrics['range'][f'{name}_{material}'] = [round(float(np.mean(abs(errors))),3),round(float(max(abs(errors))),3)]
    metrics['direct_window_change_db'] = float(np.median([r[5] for r in results]))
    metrics['target_window_change_db'] = float(np.median([r[6] for r in results]))
    print(json.dumps(metrics, ensure_ascii=False), flush=True)
    return aligned, bg, filtered, offsets[REF], metrics


def volume(scene, xset, metal, offset, antennas=RX, heights=None):
    axes = (np.arange(0 if metal else -20, (130 if metal else 140)+.1, GRID_STEP),
            np.arange(0,250.1,GRID_STEP),np.arange(20,80.1,GRID_STEP) if heights is None else heights)
    xx,yy,zz = np.meshgrid(*axes,indexing='ij', sparse=True)
    power = np.zeros(tuple(map(len,axes)))
    coherent = np.zeros_like(power, dtype=complex)
    weights = np.zeros_like(power)
    # Demodulation before linear interpolation preserves fractional-delay amplitude.
    f0 = .25
    traces = scene * np.exp(-2j*np.pi*f0*base.WINDOW)
    if metal:
        traces -= np.median(traces.real,axis=0) + 1j*np.median(traces.imag,axis=0)
    norms = np.percentile(abs(traces[:,:, (base.WINDOW>=8)&(base.WINDOW<=64)]),95,axis=(0,2))
    norms = np.maximum(norms, .25*np.median(norms[RX]))
    for group, tx in enumerate(xset):
        dtx = np.sqrt((xx-tx)**2 + yy**2 + (zz-54.5)**2)
        for ant in antennas:
            drx = np.sqrt((xx-tx-XOFF[ant])**2 + yy**2 + (zz-ZRX[ant])**2)
            delay = (dtx+drx)/DIST_PER_SAMPLE
            index = delay + offset - base.WINDOW[0]
            left = index.astype(int)
            part = index-left
            trace = traces[group,ant] / norms[ant]
            v = (1-part)*trace[left] + part*trace[left+1]
            # Positive digital frequency corresponds to the negative RF branch.
            steered = v * np.exp(-2j*np.pi*(1-f0)*delay)
            w = np.exp(-.5*((xx-tx-XOFF[ant]/2)/(.8*np.maximum(yy,18)))**2)
            power += w*abs(v)
            coherent += w*steered
            weights += w
    return axes, (power/weights).astype('f4'), (coherent/weights).astype('c8')


def run(args):
    out=args.output
    out.mkdir(exist_ok=True, parents=True)
    aligned,bg,filtered,offset,metrics = calibrate(args.attachments,out)
    imaging=next(args.attachments.glob('附件3*'))
    for name, metal in [('墙体',False),('金属柱和金属铲',True)]:
        groups = [sorted(g.values()) for g in group_measurements(imaging/name).values() if len(g)==8]
        assert len(groups)==(27 if metal else 33)
        signals=np.stack([filtered(aligned(g)-bg) for g in groups])
        xs=np.arange(len(groups))*5-(0 if metal else 20)
        axes, envelope, coherent = volume(signals, xs, metal, offset)
        parts={'envelope': envelope, 'coherent': coherent}
        for which in range(2):
            axes,magnitude,coherent=volume(signals[which::2],xs[which::2],metal,offset)
            parts[f'magnitude{which}']=magnitude
            parts[f'coherent{which}']=coherent
        if metal:
            for half, receivers in [('upper', RX[ROW[RX] < 4]), ('lower', RX[ROW[RX] >= 4])]:
                _, _, parts[half] = volume(signals, xs, metal, offset, receivers)
        else:
            second_row = RX[ROW[RX] == 1]
            _, _, row_image = volume(signals, xs, False, offset, second_row, np.array([68.5]))
            parts['row2_profile'] = abs(row_image[:, :, 0])
        tag='metal' if metal else 'walls'
        np.savez_compressed(out/f'{tag}_volume.npz',x=axes[0],y=axes[1],z=axes[2],**parts)
        print(tag,'saved',flush=True)
    (out/'calibration_scores.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('attachments',type=Path)
    parser.add_argument('output',type=Path)
    run(parser.parse_args())
