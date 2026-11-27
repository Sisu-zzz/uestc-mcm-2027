"""按实际的六种九站抽样、冻结主峰和理想点响应绘制四分面图。"""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent/"图版/metal_sampling.pdf"
ORANGE, BLUE, GRAY, PALE = "#a05234", "#285d84", "#565d66", "#eef2f5"
plt.rcParams.update({"font.family":["Arial Unicode MS","DejaVu Sans"],"font.size":8.6,
 "axes.titlesize":9.8,"axes.linewidth":.58,"axes.spines.right":False,
 "axes.spines.top":False,"axes.unicode_minus":False,"pdf.fonttype":42,
 "xtick.major.size":2.5,"ytick.major.size":2.5,"legend.frameon":False})


def data(rel):
    with (ROOT/rel).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def panel(fig,xy,letter,label):
    fig.text(*xy,letter,weight="bold",size=11)
    fig.text(xy[0]+.022,xy[1],label,size=9.6)


def draw():
    profiles=data("A题实跑/问题三/结果/metal_vertical_psf.csv")
    rows=data("A题开放探索/孔径覆盖复核/目标归属与排名.csv")
    peaks={(r["group"],r["target"]):float(r["z"]) for r in rows
           if r["domain"]=="official" and r["method"]=="soft"}
    groups=[("interlace1","交错 1",np.arange(0,27,3)),
            ("interlace2","交错 2",np.arange(1,27,3)),
            ("interlace3","交错 3",np.arange(2,27,3)),
            ("left9","连续左",np.arange(9)),
            ("middle9","连续中",np.arange(9,18)),
            ("right9","连续右",np.arange(18,27))]
    assert all(len(stations)==9 for _,_,stations in groups)
    zleft=peaks["left9","spade"]
    assert round(zleft,1)==26.9
    fig=plt.figure(figsize=(7.10,4.38))
    for x,letter,key,name,c in ((.111,"a","near","铲",ORANGE),(.580,"b","middle","柱",BLUE)):
        ax=fig.add_axes([x,.682,.366,.220])
        r=[p for p in profiles if p["candidate"]==key]
        z=[float(p["z_cm"]) for p in r]
        for k,col,ls,title in (("measured_db",c,"-","实测"),("ideal_point_db",GRAY,"--","理想点")):
            ax.plot(z,[float(p[k]) for p in r],lw=1.25,ls=ls,color=col,label=title)
        ax.axhline(-3,ls=":",color="#8a929a",lw=.72)
        ax.set(xlim=(20,80),ylim=(-16,1),xticks=[20,40,60,80],yticks=[-15,-10,-5,0],
               xlabel="高度 (cm)")
        if letter=="a":
            ax.set_ylabel("相对幅度 (dB)",labelpad=2)
        else:
            ax.legend(loc="lower center",ncol=2,fontsize=8.1,handlelength=1.6,
                      columnspacing=1.0,handletextpad=.45)
        panel(fig,(x-.028,.945),letter,name+"的垂向响应")
    tracks=fig.add_axes([.116,.138,.457,.337])
    height=fig.add_axes([.647,.138,.307,.337],sharey=tracks)
    panel(fig,(.087,.530),"c","每组实际采用的九个阵位")
    panel(fig,(.630,.530),"d","各组重建的主峰高度")
    for ax in (tracks,height):
        ax.axhspan(2.5,5.5,color=PALE,zorder=-1)
        ax.axhline(2.5,color="#adb5bf",lw=.65,zorder=-1)
        ax.set_ylim(5.57,-.57)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y",length=0,pad=3)
    for i,(key,_,stations) in enumerate(groups):
        tracks.scatter(5*np.arange(27),[i]*27,color="#c2c9d0",s=7.3,lw=0)
        tracks.scatter(5*stations,[i]*9,color=BLUE,s=17,lw=0)
        for target,c,offset,mark in (("spade",ORANGE,-.11,"o"),("column",BLUE,.11,"D")):
            height.scatter(peaks[key,target],i+offset,s=26,c=c,marker=mark,
                           label={"spade":"金属铲","column":"金属柱"}[target] if i==0 else None,lw=0,zorder=3)
    tracks.set(xlim=(-3,133),xticks=[0,30,60,90,130],yticks=list(range(6)),
               yticklabels=[label for _,label,_ in groups],xlabel="阵位的扫描坐标 x (cm)")
    height.tick_params(axis="y",labelleft=False)
    height.set(xlim=(23,52),xticks=[25,30,35,40,45,50],xlabel="峰高 (cm)")
    height.annotate(f"{zleft:.1f}",(zleft,3-.11),xytext=(1,-9),
                    textcoords="offset points",color=ORANGE,fontsize=7.8,ha="center")
    height.legend(loc="upper left",bbox_to_anchor=(-.048,.98),ncol=1,fontsize=7.7,
                  borderaxespad=0,handletextpad=.05,labelspacing=.19)
    fig.savefig(OUT,dpi=350,facecolor="white")


if __name__=="__main__":
    draw()
