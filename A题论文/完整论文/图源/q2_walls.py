"""由第2接收行冻结矩阵和评分表生成论文图版，未重新估计成像权重。"""
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import theilslopes

PAPER = Path(__file__).resolve().parents[1]
PROJECT = PAPER.parents[1]
RESULTS = PROJECT / "A题实跑/问题二/结果"
EXTRA = PROJECT / "A题实跑/墙体与晚到回波复核/结果"
OUTPUT = PAPER / "图版"
BLUE, AMBER, INK, GRAY = "#195C73", "#B86434", "#24383F", "#64767C"
fig_width = 7.15
mpl.rcParams.update({
    "font.family": ["Arial Unicode MS", "DejaVu Sans"], "font.size": 8.8,
    "axes.titlesize": 10, "axes.labelsize": 8.7, "axes.labelcolor": INK,
    "axes.edgecolor": "#92a0a4", "axes.linewidth": .6, "text.color": INK,
    "xtick.color": GRAY, "ytick.color": GRAY, "xtick.labelsize": 7.9,
    "ytick.labelsize": 7.9, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.unicode_minus": False, "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "axes.titlelocation": "left", "axes.titlepad": 6, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8, "figure.facecolor": "white"
})

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def finish(fig, stem):
    fig.savefig(OUTPUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=.045, dpi=360)
    plt.close(fig)

def gain_fit():
    data = rows(RESULTS / "gain_fit.csv")
    dist = np.array([float(r["label_cm"]) for r in data])
    amp = np.array([float(r["median_echo_amplitude"]) for r in data])
    fit = theilslopes(np.log(amp), np.log(dist))
    ref = np.exp(fit.intercept) * dist.min() ** fit.slope
    fig, (left, right) = plt.subplots(1, 2, figsize=(fig_width, 2.38),
                                      layout="constrained", gridspec_kw={"wspace": .05})
    xx = np.linspace(dist.min(), dist.max(), 200)
    left.plot(xx, 20 * np.log10((xx / dist.min()) ** fit.slope), color=BLUE, lw=2.1,
              label="稳健幂律拟合")
    left.scatter(dist, 20 * np.log10(amp / ref), s=30, color="white", edgecolor=BLUE,
                 linewidth=1.3, zorder=3, label="墙面标定组")
    left.set(title="(a)　标定距离内的实测衰减", xlabel="已知墙距（cm）",
             ylabel="相对幅度（dB）", xticks=[40,60,80,100], xlim=(36,111))
    left.grid(axis="y", alpha=.18)
    left.legend(loc="upper right", borderaxespad=.3)
    d = np.linspace(0,250,501)
    gain_db = 20*np.log10(np.clip((np.maximum(42,d)/42)**(-fit.slope),1,10**.6))
    right.axvspan(42,106, color="#E7F0F2",zorder=0)
    right.plot(d[d<=106], gain_db[d<=106],lw=2.1,color=BLUE)
    right.plot(d[d>=106], gain_db[d>=106],lw=1.8,color=BLUE,ls="--")
    for x, label, delta in [(165,"竞争峰  7.07 dB",(0,-26)),(205,"后墙  8.19 dB",(-1,10))]:
        y=float(np.interp(x,d,gain_db)); right.plot(x,y,"o",ms=4.6,color=AMBER)
        right.annotate(label,(x,y),xytext=delta,textcoords="offset points",fontsize=8,
                       ha="center",color=INK)
    right.text(75,.5,"标定范围",color=BLUE,ha="center",fontsize=8)
    right.set(title="(b)　用于成像的距离增益",xlabel="像素纵深（cm）",
              ylabel="幅度增益（dB）",xlim=(0,250),ylim=(-.3,10.8),yticks=[0,2,4,6,8,10])
    right.grid(axis="y",alpha=.18)
    finish(fig,"q2_gain")

def sections():
    a=np.load(RESULTS/"sections.npz")
    b=np.load(EXTRA/"二维主行成像.npz")
    np.testing.assert_array_equal(a["holdout_after"],b["holdout_released"])
    imgs=[a["holdout_before"],a["holdout_gain_only"],b["holdout_half_DAX"]]
    x,y=a["x"],a["y"]
    ref=max(image.max() for image in imgs)
    fig=plt.figure(figsize=(fig_width,3.40),layout="constrained")
    gs=fig.add_gridspec(2,4,width_ratios=[1,1,1,1.0],height_ratios=[1,.09],wspace=.055,hspace=.12)
    axes=[]
    for col,(title,img) in enumerate(zip(["(a) 无增益","(b) 只加增益","(c) 完整增强"],imgs)):
        ax=fig.add_subplot(gs[0,col],sharey=axes[0] if col else None);axes.append(ax)
        zz=20*np.log10(np.maximum(img/ref,1e-12))
        h=ax.imshow(zz.T,extent=[x[0]-.5,x[-1]+.5,y[0]-.5,y[-1]+.5],origin="lower",
                    aspect="auto",vmin=-35,vmax=0,cmap="magma", interpolation="nearest",rasterized=True)
        ax.set(title=title,xlim=(-20,140),ylim=(0,250),xticks=[-20,60,140],
               xlabel="横向 x（cm）",yticks=[0,50,100,150,200,250])
        if col==0:ax.set_ylabel("纵深 y（cm）")
        else:ax.tick_params(axis="y",left=False,labelleft=False)
        ax.spines[['top','right','bottom','left']].set_visible(False)
    cb=fig.colorbar(h,cax=fig.add_subplot(gs[1,:3]),orientation="horizontal",ticks=[-35,-25,-15,-5,0])
    cb.ax.set_xlabel("同一幅度参考（dB）",labelpad=1);cb.outline.set_visible(False)
    ax=fig.add_subplot(gs[0,3],sharey=axes[0])
    # The profiles share one scalar reference, as do the three maps.
    for index,(image,label,color,style) in enumerate(zip(imgs,["无增益","只加增益","完整增强"],[GRAY,AMBER,BLUE],["--",":","-"])):
        prof=20*np.log10(np.maximum(image.mean(axis=0)/ref,1e-12))
        ax.plot(prof,y,c=color,ls=style,lw=1.2 if index!=2 else 1.7,label=label)
        if index==2:
            for center in [166,204]:
                ax.plot(prof[center],center,'o',mec='white',mew=.6,ms=4.3,color=BLUE)
    ax.set(title="(d) 横向平均",xlabel="幅度（dB）",xlim=(-43,-2),xticks=[-40,-20],ylim=(0,250))
    ax.tick_params(axis="y",left=False,labelleft=False)
    ax.grid(axis="x",alpha=.17)
    legend_ax=fig.add_subplot(gs[1,3]);legend_ax.axis("off")
    handles,labels=ax.get_legend_handles_labels()
    legend_ax.legend(handles,labels,loc="upper center",fontsize=7.3,ncol=1,handlelength=1.45,
                     borderaxespad=0,handletextpad=.4,labelspacing=.1)
    finish(fig,"q2_sections")

def support():
    b=np.load(EXTRA/"二维主行成像.npz");x=b["x"]
    fits=json.loads((RESULTS/"summary.json").read_text())
    data=rows(PROJECT/"A题开放探索/论文图文/主图缺口评分.csv")
    records={r["model"]:r for r in data if r["image"]=="half_DAX"}
    fig,(geo,marks)=plt.subplots(1,2,figsize=(fig_width,2.67),layout="constrained",
                                gridspec_kw={"width_ratios":[1,.99],"wspace":.08})
    geo.axvspan(25,106,alpha=.07,color=BLUE)
    geo.scatter(np.arange(-20,141,5),np.zeros(33),s=6,color=GRAY)
    geo.text(-20,8,"扫描轨迹",color=GRAY,fontsize=7.8)
    for key,col,label in [('front',AMBER,'前墙 A'),('rear',BLUE,'后墙 B')]:
        model=fits[key];y=model['y_at_60_cm']+model['slope']*(x-60)
        mask=b["holdout_half_DAX_"+key]
        # Keep each supported pixel, even when it is an isolated column.
        geo.plot(x,y,ls=':',lw=1.05,color=GRAY)
        geo.scatter(x[mask],y[mask],marker='s',s=6,color=col,zorder=3)
        geo.text(-18,model['y_at_60_cm']+(13 if key=='front' else 8),label,color=col,fontsize=8.4)
    geo.plot([25,106],[37,56],color="#333B3F",ls="--",lw=1.1)
    geo.set(title="(a) 墙线与实际支持列",xlabel="扫描方向 x（cm）",ylabel="纵深 y（cm）",
            xlim=(-23,144),ylim=(-6,240),xticks=[-20,20,60,100,140],yticks=[0,50,100,150,200])
    geo.grid(axis="y",alpha=.18)
    modes=[('实测缺口',None),('题图前缘','diagram front edge'),('双程射线','diagram rays'),('波形估端点','front_ray')]
    for level,(tag,key) in enumerate(modes):
        r=records[key or 'diagram rays'];val=r['predicted_cm'] if key else r['gap_cm']
        lo,hi=map(int,val.split('..'));col=BLUE if key is None else '#889C9F'
        marks.plot([lo,hi],[level,level],color=col,lw=4.8,solid_capstyle="butt")
        marks.text((lo+hi)/2,level-.15,f'{lo}～{hi} cm',ha='center',va='bottom',fontsize=7.7,color=INK)
    marks.set(title="(b) 后墙中段的覆盖区间",xlabel="扫描方向 x（cm）",xlim=(-23,144),
              xticks=[-20,20,60,100,140],yticks=np.arange(4),yticklabels=[tag for tag,key in modes],ylim=(3.55,-.62))
    marks.spines['left'].set_visible(False);marks.tick_params(axis='y',length=0,pad=.5,labelsize=7.6)
    marks.grid(axis="x",alpha=.17)
    finish(fig,"q2_shadow")

if __name__=="__main__":
    OUTPUT.mkdir(parents=True,exist_ok=True)
    gain_fit()
    sections()
    support()
