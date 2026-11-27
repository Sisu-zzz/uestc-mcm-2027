"""Rebuild the two Chinese figures from the frozen v1 front end and held-out DAT."""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy import fft

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
Q1 = ROOT / "A题实跑/问题一"
RESULTS = Q1 / "结果/改进验证"
CODE = Q1 / "代码"
sys.path.insert(0, str(CODE))
from capture import CM, F, RATE, REF, RX, SEP, U, align_one, chirp_filter, subtract_templates, synchronized
from diagnostics import ratio_db
from estimators import BAND, plane_spectra
from refinement import register_packets

DT = 1e9 / RATE
EXAMPLE = ("plate", 2)
REPS = [REF, 17, 56]
BLUE, ORANGE, INK = "#00669a", "#b14d00", "#272d35"
CHANNELS = [("第4行第5阵元（参照）", INK, "--"), ("第3行第2阵元", BLUE, "-"), ("第8行第1阵元", ORANGE, "-.")]
FIG1 = "图1_留出平面通道均衡.png"
FIG2 = "图2_直达抑制与目标回波.png"


def check_frozen():
    archive = ROOT / "A题实跑/A题冻结版v1-20261126.zip"
    paths = [RESULTS / n for n in ["calibration_model.npz", "representative.npz", "suppression_validation.csv"]]
    paths.extend(CODE / n for n in ["capture.py", "diagnostics.py", "estimators.py", "refinement.py"])
    with ZipFile(archive) as bundle:
        with ZipFile(io.BytesIO(bundle.read("复现包/问题一实测与开源对照.zip"))) as q1:
            for p in paths:
                if p.read_bytes() != q1.read(p.relative_to(Q1.parent).as_posix()):
                    raise ValueError(f"Frozen file mismatch: {p}")
    return hashlib.sha256(archive.read_bytes()).hexdigest()


def replay(folder, distance, model, filt):
    ids, signals, unmatched = synchronized(folder)
    registered = np.stack([align_one(v, filt, model["anchor"], model["registration_centers"].reshape(8, 8))
                           for v in signals])
    registered, _ = register_packets(registered, model["fractional_reference"])
    residual, _ = subtract_templates(registered, model["empty_templates"], "gated")
    raw, clean = registered.mean(0), residual.mean(0)
    eq = model["window_equalizer"]
    before, after = (fft.ifft(fft.fft(trace) * eq) for trace in (raw, clean))
    offset = model["offset_samples"]
    lag = np.hypot(2 * distance, SEP) / CM + offset[REF]
    gate = np.abs(U - lag[:, None]) <= 3
    direct_db = np.median(ratio_db(after, before, np.abs(U) <= 3))
    target_db = np.median(ratio_db(after, before, gate))
    a, b = (v[RX] * gate[RX] for v in (after, before))
    cosine = np.abs(np.sum(a.conj() * b, axis=1)) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    pre = plane_spectra(clean, distance, offset)
    return dict(before_spectra=pre[REPS], after_spectra=(pre * eq)[REPS], with_direct=before[REPS],
                after_subtraction=after[REPS], gate=gate[REPS], gate_center_ns=float(lag[REF] * DT),
                ids=[int(i) for i in ids], unmatched=int(unmatched),
                scores=[float(direct_db), float(target_db), float(np.median(cosine))])


def load(rows):
    root = next((ROOT / "竞赛题目").glob("A*/附件/附件2-测距数据"))
    metrics = ["direct_db", "echo_gate_db", "echo_gate_shape_cosine"]
    diffs = []
    filt = chirp_filter(1)
    with np.load(RESULTS / "calibration_model.npz") as source:
        model = dict(source)
    assert len(rows) == 20
    for r in rows:
        material, group = r["material"], int(r["group"])
        assert group % 2 == 0
        parent = root / {"wall":"墙体数据", "plate":"金属板数据"}[material]
        folder, = parent.glob(f"data{group}-*cm")
        measured = replay(folder, float(r["truth_cm"]), model, filt)
        target = [float(r[k]) for k in metrics]
        np.testing.assert_allclose(measured["scores"], target, rtol=0, atol=1e-5)
        diffs.append(np.abs(np.array(measured["scores"]) - target))
        if (material, group) == EXAMPLE:
            ex = measured
            inputs = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted(folder.glob("*.dat"))}
    with np.load(RESULTS / "representative.npz") as published:
        np.testing.assert_array_equal(published["indices"], REPS)
        for k in ("before_spectra", "after_spectra", "with_direct", "after_subtraction", "gate"):
            np.testing.assert_allclose(ex[k], published[k], atol=1e-6, rtol=1e-6)
    return ex, inputs, np.max(diffs, axis=0).tolist()


def style():
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ("PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", "Arial Unicode MS") if f in available)
    mpl.rcParams.update({"font.family":[font, "DejaVu Sans"], "font.size":8.3, "axes.titlesize":8.9,
                         "axes.titleweight":"bold", "axes.labelsize":8.1, "xtick.labelsize":7.3,
                         "ytick.labelsize":7.3, "legend.fontsize":7.5, "axes.spines.top":False,
                         "axes.spines.right":False, "axes.linewidth":0.65, "axes.edgecolor":"#4e5359",
                         "axes.labelcolor":INK, "text.color":INK, "xtick.color":INK, "ytick.color":INK,
                         "xtick.major.size":2.5, "ytick.major.size":2.5, "axes.axisbelow":True,
                         "savefig.facecolor":"white"})
    

def decibels(amplitude):
    return 20 * np.log10(np.maximum(amplitude, 1e-15))


def figure_one(ex, out):
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.1), sharex="col", sharey="col")
    fig.subplots_adjust(left=.112, right=.985, bottom=.17, top=.80, wspace=.44, hspace=.21)
    rf = (4 * (1 - F[BAND]))[::-1]
    fixed_ref = ex["before_spectra"][0]
    ref_wave = np.max(np.abs(fft.ifft(np.where(BAND, fixed_ref, 0))))
    ref_spectrum = np.max(np.abs(fixed_ref[BAND]))
    for row, key in enumerate(["before_spectra", "after_spectra"]):
        spectra = ex[key]
        waves = fft.ifft(np.where(BAND, spectra, 0)).real / ref_wave
        for j, (name, color, line) in enumerate(CHANNELS):
            kw = dict(color=color, ls=line, lw=1.0, label=name, zorder=3 if j == 0 else 2)
            axes[row, 0].plot(DT * U, waves[j], **kw)
            axes[row, 1].plot(rf, decibels(np.abs(spectra[j, BAND][::-1]) / ref_spectrum), **kw)
            phase = np.angle((spectra[j, BAND] / spectra[0, BAND])[::-1], deg=True)
            for segment in np.split(np.arange(len(rf)), np.flatnonzero(np.abs(np.diff(phase)) > 180) + 1):
                axes[row, 2].plot(rf[segment], phase[segment], **kw)
        for ax in axes[row]:
            ax.grid(axis="y", color="#dce2e6", lw=.45)
        axes[row, 0].set(xlim=(-2, 3), xticks=[-2,0,2], ylim=(-1.35,1.35), yticks=[-1,0,1])
        axes[row, 1].set(xlim=(2.29,3.71), xticks=[2.4,3,3.6], yticks=[-30,-15,0])
        axes[row, 2].set(xlim=(2.29,3.71), xticks=[2.4,3,3.6], ylim=(-186,186), yticks=[-180,0,180])
    for ax, title in zip(axes[0], ["(a) 时域波形（实部）", "(b) 幅度谱 (dB)", "(c) 相对相位谱 (°)"]):
        ax.set_title(title, loc="left", pad=4)
    axes[0, 0].set_ylabel("均衡前\n相对幅度")
    axes[1, 0].set_ylabel("均衡后\n相对幅度")
    axes[1, 0].set_xlabel("扣除几何时延后的时间 (ns)")
    for ax in axes[1,1:]: ax.set_xlabel("射频频率 (GHz)")
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.51,.985),
               ncol=3, frameon=False, handlelength=2.6, columnspacing=2.3)
    fig.savefig(out / FIG1, dpi=400)
    plt.close(fig)


def figure_two(ex, rows, out):
    fig = plt.figure(figsize=(6.3, 3.0))
    grid = fig.add_gridspec(2, 2, left=.093, right=.98, top=.84, bottom=.20,
                            width_ratios=[1.33,1], hspace=.76, wspace=.34)
    signal = fig.add_subplot(grid[:,0])
    groups = [fig.add_subplot(grid[k,1]) for k in range(2)]
    before = np.abs(ex["with_direct"][0])
    after = np.abs(ex["after_subtraction"][0])
    norm = before.max()
    t = U*DT
    gate_center = ex["gate_center_ns"]
    for center, color, name in [(0,"#c2ccd1","直达窗"),(gate_center,"#eed6ab","目标窗")]:
        signal.axvspan(center-.75,center+.75,color=color, alpha=.68, lw=0)
        signal.text(center, 1.7, name, ha="center", va="bottom", fontsize=7.3)
    for vals, color, line, name in [(before,INK,"--","减背景前"),(after,BLUE,"-","减背景后")]:
        signal.plot(t,decibels(vals/norm), color=color, ls=line, lw=1.05, label=name)
    shown=(t>=-2.5)&(t<=9.5)
    floor = min(-60, 10*np.floor(min(decibels(after[shown]/norm).min(),decibels(before[shown]/norm).min()) / 10))
    signal.set(xlim=(-2.5,9.5), xticks=[-2,0,2,4,6,8], ylim=(floor,9), yticks=np.arange(0,floor-1,-20),
               ylabel="归一化包络 (dB)", xlabel="相对空场直达峰的时间 (ns)")
    signal.set_title("(a) 金属板第2组 · 参照通道", loc="left", pad=6)
    signal.grid(axis="y",color="#dce2e6", lw=.5)
    signal.legend(loc="lower left", frameon=True, framealpha=.94, edgecolor="none",
                  borderpad=.2, handlelength=2.2, labelspacing=.3)
    for ax,key,title in zip(groups, ["direct_db","echo_gate_db"], ["(b) 直达窗","(c) 目标窗"]):
        median=np.median([float(r[key]) for r in rows])
        ax.axhline(median, color="#6a7278", ls=(0,(3,2)), lw=.8, zorder=1)
        for material, dx, marker, color in [("wall",-.22,"o",BLUE),("plate",.22,"^",ORANGE)]:
            selected=[r for r in rows if r["material"]==material]
            ax.scatter([int(r["group"])+dx for r in selected],[float(r[key]) for r in selected],
                       s=12, marker=marker, color=color, label={"wall":"墙体", "plate":"金属板"}[material],zorder=3)
        ax.set_xlim(.5,21)
        ax.set_xticks([2,6,10,14,18])
        ax.set_ylabel("能量变化 (dB)", labelpad=1)
        ax.set_title(title,loc="left",pad=3)
        ax.grid(axis="y",color="#e1e5e8",lw=.45)
    groups[0].tick_params(labelbottom=False)
    groups[1].set_xlabel("偶数留出组编号",labelpad=2.5)
    h,l=groups[0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper right",bbox_to_anchor=(.995,.995),ncol=2,frameon=False,
               handlelength=.8, columnspacing=.75, handletextpad=.35)
    fig.savefig(out / FIG2, dpi=400)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE)
    out=parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    sha=check_frozen()
    with (RESULTS / "suppression_validation.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    ex,inputs,deltas=load(rows)
    style()
    figure_one(ex,out)
    figure_two(ex,rows,out)
    medians={k:float(np.median([float(r[k]) for r in rows]))
             for k in ("direct_db","echo_gate_db","echo_gate_shape_cosine")}
    # Only the three displayed channels and the 20 plotted groups are needed to edit the figures.
    np.savez_compressed(out / "图源数据.npz", sample_lags_ns=DT*U, frequencies_digital_GHz=4*F[BAND],
                        frequencies_RF_GHz=4*(1-F[BAND]), receiver_id=np.array(REPS),
                        spectra_before=ex["before_spectra"][:,BAND], spectra_after=ex["after_spectra"][:,BAND],
                        before_subtraction=ex["with_direct"][0], after_subtraction=ex["after_subtraction"][0],
                        target_gate=ex["gate"][0], direct_gate=(abs(U)<=3), group=[int(r["group"]) for r in rows],
                        material=[r["material"] for r in rows],
                        direct_change_dB=[float(r["direct_db"]) for r in rows],
                        target_change_dB=[float(r["echo_gate_db"]) for r in rows])
    channel_scores = []
    for i, c in enumerate(CHANNELS):
        entry = {"channel": c[0]}
        for key in ("before_spectra", "after_spectra"):
            ratio = ex[key][i,BAND] / ex[key][0,BAND]
            entry[key] = {"median_abs_gain_difference_dB":float(np.median(abs(decibels(abs(ratio))))),
                          "median_abs_wrapped_phase_deg":float(np.median(abs(np.angle(ratio,deg=True))))}
        channel_scores.append(entry)
    frozen=RESULTS.relative_to(ROOT)
    evidence=dict(frozen_v1_sha256=sha, selected_example={"target":"metal plate","group":2,
                  "nominal_distance_cm":48,"common_packet_ids":ex["ids"],"unmatched_rows":ex["unmatched"],
                  "raw_dat_sha256":inputs,"representative_array":str(frozen/"representative.npz"),
                  "channel_labels":[c[0] for c in CHANNELS],"flat_zero_based_channel_ids":REPS,
                  "direct_gate_ns":[-.75,.75],"target_gate_center_ns":ex["gate_center_ns"],
                  "target_gate_half_width_ns":.75,
                  "target_gate_sample_times_ns":(DT*U[ex["gate"][0]]).tolist()},
                  sample_rate_GHz=4.0, digital_bin_range_GHz=[min(4*F[BAND]),max(4*F[BAND])],
                  per_group_scores=str(frozen/"suppression_validation.csv"),
                  groups=len(rows), group_medians=medians, example_channel_scores=channel_scores,
                  example_group_medians=[float(r[k]) for r in rows if r["material"]=="plate" and r["group"]=="2"
                                        for k in medians],
                  maximum_absolute_replay_error=dict(zip(medians,deltas)))
    (out/"figure_data.json").write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+"\n")
    print(medians)


if __name__=="__main__":
    main()
