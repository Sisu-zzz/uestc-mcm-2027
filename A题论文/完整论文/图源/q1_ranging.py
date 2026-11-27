"""绘制问题一三张图。输入为冻结实测频谱、窗内能量与逐组结果。"""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[1]
SOURCE = ROOT / "A题论文/问题一/制图"
RESULTS = ROOT / "A题实跑/问题一/结果/改进验证"
OUT = PAPER / "图版"
TEAL, RUST, INK, GRAY = "#195C73", "#B86434", "#24383F", "#64767C"
mpl.rcParams.update({
    "font.family":["Arial Unicode MS", "DejaVu Sans"], "font.size":8.8,
    "axes.titlesize":9.5, "axes.labelsize":8.8, "axes.labelcolor":INK,
    "axes.edgecolor":"#92a0a4", "axes.linewidth":.6, "text.color":INK,
    "xtick.color":GRAY,"ytick.color":GRAY,"xtick.labelsize":8,"ytick.labelsize":8,
    "xtick.major.size":3,"ytick.major.size":3,"axes.spines.top":False,"axes.spines.right":False,
    "axes.unicode_minus":False,"pdf.fonttype":42,"mathtext.fontset":"stix",
    "axes.titlelocation":"left","axes.titlepad":5,"axes.axisbelow":True,
    "legend.frameon":False,"legend.fontsize":8.2,"figure.facecolor":"white"})
def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def db(x):
    return 20*np.log10(np.maximum(np.abs(x),1e-12))

def equalization(data):
    t=data["sample_lags_ns"]
    n=len(t)
    idx=np.rint(data["frequencies_digital_GHz"]/4*n).astype(int)
    rf=data["frequencies_RF_GHz"]
    ref=data["spectra_before"][0]
    spectra=np.zeros(n,dtype=complex);spectra[idx]=ref
    ref_wave=np.max(np.abs(np.fft.ifft(spectra)))
    labels=["参照路（4 行 5 号）","3 行 2 号","8 行 1 号"]
    fig,axs=plt.subplots(2,3,figsize=(7.14,3.15),sharex="col",sharey="col")
    fig.subplots_adjust(left=.095,right=.985,bottom=.15,top=.81,wspace=.48,hspace=.17)
    for i,key in enumerate(["spectra_before","spectra_after"]):
        for j,(s,color,ls) in enumerate(zip(data[key],[INK,TEAL,RUST],["--","-","-."])):
            spectra[idx]=s
            style=dict(color=color,ls=ls,lw=1.1,label=labels[j])
            axs[i,0].plot(t,np.fft.ifft(spectra).real/ref_wave,**style)
            axs[i,1].plot(rf,db(s/np.max(np.abs(ref))),**style)
            phi=np.angle(s/data[key][0],deg=True)
            for segment in np.split(np.arange(len(rf)),np.flatnonzero(np.abs(np.diff(phi))>180)+1):
                axs[i,2].plot(rf[segment],phi[segment],**style)
        for a in axs[i]: a.grid(axis="y",lw=.5,color="#dce2e3")
        axs[i,0].set(xlim=(-2,3),ylim=(-1.32,1.32),yticks=[-1,0,1])
        axs[i,0].set_ylabel(["均衡前","均衡后"][i]+"\n相对幅度")
        axs[i,1].set(ylim=(-37,3.5),yticks=[-30,-15,0])
        axs[i,2].set(ylim=(-186,186),yticks=[-180,0,180])
    for a,lab in zip(axs[0],["(a) 几何校正后的波形","(b) 幅度谱 / dB","(c) 相位差 / °"]):
        a.set_title(lab)
    for a,lab in zip(axs[1],["相对时间 / ns","射频 / GHz","射频 / GHz"]):a.set_xlabel(lab)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="upper center",ncol=3)
    fig.savefig(OUT/"q1_equalization.pdf");plt.close(fig)

def leakage(data):
    t=data["sample_lags_ns"]
    before=np.abs(data["before_subtraction"])
    after=np.abs(data["after_subtraction"])
    fig,axes=plt.subplots(1,3,figsize=(7.15,2.48),gridspec_kw={"width_ratios":[1.8,1,1]},layout="constrained")
    a=axes[0]
    a.axvspan(-.75,.75,color="#e1e9eb",label="_")
    center=3.1391329353284267
    a.axvspan(center-.75,center+.75,color="#f4e2cf",label="_")
    a.plot(t,db(before/before.max()),ls="--",lw=1.15,c=INK,label="扣除前")
    a.plot(t,db(after/before.max()),lw=1.4,c=TEAL,label="扣除后")
    a.text(0,2.2,"直达",ha="center",fontsize=8)
    a.text(center,2.2,"目标",ha="center",fontsize=8)
    a.set(xlim=(-2.5,9),ylim=(-57,8),yticks=[-50,-25,0],xlabel="相对直达峰时间 / ns",ylabel="归一化包络 / dB",title="(a) 金属板第 2 组")
    a.legend(loc="lower right",fontsize=8)
    for a,key,title in zip(axes[1:],["direct_change_dB","target_change_dB"],["(b) 直达窗","(c) 目标窗"]):
        y=data[key]
        for kind,mark,color,name,shift in [("wall","o",TEAL,"墙体",-.22),("plate","^",RUST,"金属板",.22)]:
            use=data["material"]==kind
            a.scatter(data["group"][use]+shift,y[use],s=18,c=color,marker=mark,label=name)
        a.axhline(np.median(y),ls="--",c=GRAY,lw=1)
        a.set(xlim=(.2,21.8),xticks=[2,10,20],xlabel="留出组号",title=title)
    axes[1].set_ylabel("能量变化 / dB")
    axes[2].legend(loc="lower right",fontsize=7)
    for a in axes:a.grid(axis="y",lw=.5,color="#dce2e3")
    fig.savefig(OUT/"q1_leakage.pdf");plt.close(fig)

def ranges():
    groups=rows(RESULTS/"held_out_ranges.csv")
    channels=rows(SOURCE/"金属板第2组逐通道测距.csv")
    fig,axes=plt.subplots(1,2,figsize=(7.15,2.32),layout="constrained",gridspec_kw={"width_ratios":[1.15,1.25]})
    ax=axes[0]
    for r in channels:
        y=float(r["相位细化垂距_cm"])
        ax.scatter(int(r["阵列行"])+(int(r["行内阵元序号"])-4.5)*.065,y,marker="o",s=13,alpha=.85,color=TEAL)
    ax.axhline(48.729,color=RUST,lw=1.2,ls="--",label="63 路中位数")
    ax.scatter(8+(1-4.5)*.065,41.277,marker="o",s=29,color=RUST,zorder=6)
    ax.annotate("41.28 cm",xy=(7.77,41.277),xytext=(5.1,41.0),fontsize=8,color=RUST)
    ax.set(xticks=[1,2,3,4,5,6,7,8],xlabel="阵列行号",ylabel="逐路垂距 / cm",title="(a) 金属板第 2 组的 63 路估计")
    ax.legend(loc="upper left",fontsize=7.6)
    ax=axes[1]
    ax.axhline(0,color=GRAY,lw=1)
    for material,color,mk,delta,name in [("wall",TEAL,"o",-.23,"墙体"),("plate",RUST,"^",.23,"金属板")]:
        group=[r for r in groups if r["material"]==material]
        gx=np.array([int(r["group"]) for r in group])+delta
        err=[float(r["signed_error_cm"]) for r in group]
        ax.vlines(gx,0,err,color=color,lw=1.2,alpha=.75)
        ax.scatter(gx,err,color=color,marker=mk,s=24,label=name,zorder=5)
    ax.set(xlim=(.4,21.6),xticks=[2,6,10,14,18],ylim=(-.82,.84),yticks=[-.6,-.3,0,.3,.6],xlabel="留出组号",ylabel="估计值减标称值 / cm",title="(b) 20 组留出测距的有符号偏差")
    ax.legend(loc="upper right",fontsize=7.6,ncol=2)
    for a in axes:a.grid(axis="y",lw=.5,color="#dce2e3")
    fig.savefig(OUT/"q1_ranges.pdf");plt.close(fig)
if __name__=="__main__":
    with np.load(SOURCE/"图源数据.npz") as d:
        equalization(d)
        leakage(d)
    ranges()

