"""Fit a vertical specular plane on training positions and freeze holdout predictions."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from observe import calibrate, identity, measure, path_delay, write_csv
from signals import RAW, background, paths


def plane_fit(x, t, offset):
    # d=d0+s*x is the horizontal perpendicular distance to a vertical plane.
    def residuals(p):
        return path_delay(p[0]+p[1]*x)+offset-t
    fit = least_squares(residuals,[50,.05],bounds=([1,-.99],[250,.99]),
                        loss='soft_l1',f_scale=.15,xtol=1e-12,ftol=1e-12)
    d0, s = fit.x
    if min(d0+s*x) <= 0:
        raise ValueError('Plane crosses the scan line within fitted observations')
    cosine = np.sqrt(1-s**2)
    return dict(d0_cm=d0, distance_slope=s, intercept_y_cm=d0/cosine,
                slope_y_per_x=s/cosine, angle_from_positive_x_deg=np.rad2deg(np.arcsin(s)))


def predict(x, plane, offset):
    return path_delay(plane['d0_cm']+plane['distance_slope']*x)+offset


def save_json(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main(raw, out):
    out.mkdir(exist_ok=True,parents=True)
    scan, empty, walls = paths(raw)
    bg = background(empty)
    cal, detector = calibrate(walls,bg)
    obs = measure(scan,bg,detector,'train')
    active = [r for r in obs if r['status']=='ok']
    x = np.array([r['x_cm'] for r in active])
    t = np.array([r['observed_delay_ns'] for r in active])
    offsets = np.array([r['offset_ns'] for r in cal])
    offset = np.median(offsets)
    plane = plane_fit(x,t,offset)
    baseline = np.median(t)
    trainpred = predict(x,plane,offset)
    xmin,xmax = int(x.min()), int(x.max())
    cal_ranges = [r['distance_cm'] for r in cal]
    x_ref = x - plane['distance_slope']*(plane['d0_cm']+plane['distance_slope']*x)
    errors = t - trainpred
    model = dict(reference='compressed direct-path peak; echo envelope peak after empty subtraction',
                 offset_ns=offset, baseline_constant_ns=baseline, plane=plane,
                 calibration_offset_range_ns=[offsets.min(),offsets.max()],
                 calibration_distance_range_cm=[min(cal_ranges),max(cal_ranges)],
                 calibration_delay_rmse_ns=np.sqrt(np.mean((offsets-offset)**2)),
                 train_counts=dict(Counter(r['status'] for r in obs)),
                 valid_train_j=[r['j'] for r in active], train_sensor_span_cm=[xmin,xmax],
                 specular_x_span_cm=[x_ref.min(),x_ref.max()],
                 train_mae_ns=np.mean(np.abs(errors)), train_rmse_ns=np.sqrt(np.mean(errors**2)),
                 baseline_train_mae_ns=np.mean(abs(t-baseline)))
    predictions = []
    for j,path in enumerate(scan,1):
        if j%3 != 0:
            continue
        info = identity(j,path)
        xpos = info['x_cm']
        pred = predict(xpos,plane,offset)
        predictions.append({**info,'predicted_delay_ns':pred,'geometric_excess_delay_ns':pred-offset,
                            'constant_baseline_ns':baseline,
                            'inside_train_sensor_span':int(xmin<=xpos<=xmax)})
    for r in obs:
        r['fitted_delay_ns'] = predict(r['x_cm'],plane,offset)
    save_json(out/'model.json',model)
    save_json(out/'detector.json',detector)
    write_csv(out/'calibration.csv',cal)
    write_csv(out/'train_observations.csv',obs)
    write_csv(out/'predictions.csv',predictions)
    print(json.dumps(model,indent=2,ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=RAW)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.raw,args.out)
