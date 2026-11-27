"""从冻结结果和题面原图绘制论文插图。理论图均明确标注示意。"""
import argparse
import csv
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[2]
RUN = ROOT / "A题实跑"
OPEN = ROOT / "A题开放探索"
Q2 = RUN / "问题二/结果"
Q3 = RUN / "问题三/结果"
REVIEW = RUN / "墙体与晚到回波复核/结果"
INK, GRAY, LIGHT = "#20242a", "#5b6570", "#ced4da"
BLUE, RUST, TEAL = "#245780", "#a4482d", "#16766f"
RADAR = "cividis"
plt.rcParams.update({
    "font.family": ["Arial", "PingFang SC", "DejaVu Sans"],
    "font.size": 9.2, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": INK, "axes.linewidth": .65, "axes.spines.top": False,
    "axes.spines.right": False, "axes.unicode_minus": False,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2, "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    "xtick.major.pad": 2.1, "ytick.major.pad": 2.1, "legend.frameon": False,
    "legend.fontsize": 8.4, "mathtext.fontset": "stix", "pdf.fonttype": 42,
})


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def panel(fig, x, y, tag, title):
    fig.text(x, y, tag, weight="bold", size=12, va="baseline")
    fig.text(x+.029, y, title, size=10.0, va="baseline")


def finish(fig, output, name):
    fig.savefig(output/name, dpi=350, facecolor="white")
    plt.close(fig)


def relative_db(a, reference):
    return 20*np.log10(np.maximum(np.abs(a)/reference, 1e-12))


def map_view(ax, x, y, matrix, floor=-35):
    return ax.pcolormesh(x, y, matrix.T, vmin=floor, vmax=0, cmap=RADAR,
                         shading="nearest", rasterized=True)


def scale(fig, im, cax, ticks, label, orientation="vertical"):
    c = fig.colorbar(im, cax=cax, ticks=ticks, orientation=orientation)
    c.outline.set_linewidth(.45)
    c.ax.tick_params(labelsize=7.7, length=2, pad=2)
    c.set_label(label, fontsize=8.5, labelpad=3)
    return c


def arrow(ax, start, end, color=INK, lw=.8, size=10):
    a = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=size,
                        shrinkA=0, shrinkB=0, color=color, lw=lw)
    ax.add_patch(a)


def photo_from_problem(page):
    problem, = (ROOT/"竞赛题目").glob("A 题*/*.pdf")
    with TemporaryDirectory() as tmp:
        prefix = Path(tmp)/"photo"
        subprocess.run(["pdfimages", "-f", str(page), "-l", str(page),
                        "-png", str(problem), str(prefix)], check=True)
        return plt.imread(sorted(Path(tmp).glob("photo-*.png"))[0])


def overview(output):
    fig = plt.figure(figsize=(7.1, 3.55))
    links = fig.add_axes([0,0,1,1], xlim=(0,1), ylim=(0,1))
    links.axis("off")
    centers = [.167,.505,.842]
    links.text(.5,.935,"空场记录  ·  已知垂距的墙体与金属板",ha="center",size=10.0)
    arrow(links,(.5,.906),(.5,.852),BLUE)
    links.text(.5,.81,"同一套通道校准：相对时延、幅相均衡与空场参考",
               ha="center",color=BLUE,size=10.1)
    links.plot([centers[0],centers[-1]],[.755,.755],color=BLUE,lw=.85)
    for x in centers:
        links.plot([x,x],[.775 if x==centers[1] else .755,.729],color=BLUE,lw=.85)
        arrow(links,(x,.734),(x,.699),BLUE,size=8)
    for x, tag, title, sub, result, check in zip(
        centers, "abc", ("平面测距","墙体剖面","三维定位"),
        ("材料模板匹配","第 2 接收行反投影","63 路三维聚焦"),
        ("墙与板的垂距","墙线及可见区间","墙面与散射中心"),
        ("20 组标称距离","11 个留出阵位","9 个金属场留出阵位"),
    ):
        panel(fig,x-.126,.650,tag,title)
        links.text(x,.574,sub,ha="center",size=8.6,color=GRAY)
        links.text(x,.139,result,ha="center",size=9.1)
        links.text(x,.065,check,ha="center",size=8.1,color=GRAY)
    layout = fig.add_axes([.045,.207,.244,.324],xlim=(-.16,3.65),ylim=(-1.05,1.04))
    layout.axis("off")
    layout.plot([0,0],[-.66,.66],c=GRAY,lw=.85)
    layout.plot([3.3,3.3],[-.72,.72],c=INK,lw=1.45)
    layout.plot([0,3.3,0],[-.53,0,.53],c=BLUE,lw=1.15)
    layout.plot([0,3.3],[0,0],":",c=GRAY,lw=.75)
    layout.scatter([0,0],[-.53,.53],s=13,color=INK)
    layout.text(1.65,.07,r"$d$",ha="center",size=10)
    layout.text(3.30,-1.015,"标定平面",ha="center",size=8.1)
    layout.text(.0,.75,"阵面",ha="center",size=8.1)
    with np.load(REVIEW/"二维主行成像.npz") as a:
        dem = a["holdout_half_DAX"]
        w = fig.add_axes([.386,.244,.242,.278])
        map_view(w,a["x"],a["y"],relative_db(dem,dem.max()),-35)
        w.set(xticks=[-20,60,140],yticks=[0,100,200],xlim=(-20,140),ylim=(0,250))
        w.tick_params(labelsize=6.5,length=1.7)
    with np.load(Q3/"metal_primary.npz") as d:
        volume = d["holdout_soft"]
        m = fig.add_axes([.758,.244,.167,.278])
        map_view(m,d["x"],d["y"],relative_db(volume.max(axis=2),volume.max()),-30)
        m.set(xticks=[0,65,130],yticks=[0,100,200],xlim=(0,130),ylim=(0,250))
        m.tick_params(labelsize=6.5,length=1.7)
    for ax in (w,m):
        ax.set_xlabel(r"$x$ (cm)",size=7.1,labelpad=1)
        ax.set_ylabel(r"$y$ (cm)",size=7.1,labelpad=1)
    finish(fig,output,"overview.pdf")


def array_geometry(output):
    fig = plt.figure(figsize=(7.10,2.94))
    p = fig.add_axes([.011,.052,.362,.814])
    p.imshow(photo_from_problem(3))
    p.axis("off")
    panel(fig,.019,.93,"a","题面阵列照片")
    panel(fig,.458,.93,"b","阵元坐标与第 2 接收行")
    ax = fig.add_axes([.479,.16,.486,.677])
    delays = records(RUN/"问题一/结果/改进验证/channel_delays.csv")
    coords = {(int(t["row"]),int(t["array_column"])) for t in delays}
    assert len(coords)==63
    for row, col in sorted(coords):
        x,z=3.5*(8-col),75.5-7*(row-1)
        if (row,col)==(4,10):
            ax.scatter(x,z,s=23,marker="s",facecolor="white",edgecolor=BLUE,lw=1.0,zorder=5)
        else:
            ax.scatter(x,z,s=16 if row==2 else 11,facecolor=BLUE if row==2 else LIGHT,lw=0,zorder=3)
    ax.axhline(68.5,color=LIGHT,lw=.7,zorder=0)
    ax.scatter(0,54.5,s=37,color=RUST,marker="^",zorder=5)
    ax.annotate("发射天线",(0,54.5),(10.5,59.5),color=RUST,ha="center",
                arrowprops=dict(arrowstyle="-",lw=.65,color=RUST),size=8.6)
    ax.annotate("校准参照",(-7,54.5),(-16,49.5),color=BLUE,ha="center",
                arrowprops=dict(arrowstyle="-",lw=.65,color=BLUE),size=8.6)
    ax.set(xlim=(28,-32),ylim=(22.5,80),xticks=[21,7,0,-14,-28],
           yticks=[26.5,40.5,54.5,68.5,75.5],xlabel="相对发射天线的横向位置 x (cm)",
           ylabel="高度 z (cm)")
    finish(fig,output,"array_geometry.pdf")


def reflection(output):
    fig, (a,b)=plt.subplots(1,2,figsize=(7.10,2.85))
    fig.subplots_adjust(left=.038,right=.966,top=.82,bottom=.11,wspace=.29)
    panel(fig,.035,.915,"a","平面反射的镜像路程")
    panel(fig,.551,.915,"b","等走时轨迹的交点")
    for ax in (a,b):
        ax.axis("off")
        ax.set_aspect("equal")
    a.set(xlim=(-3.05,3.05),ylim=(-.53,4.2))
    a.plot([-2.55,2.62],[0,0],color=GRAY,lw=.85)
    a.plot([-2.55,2.62],[2,2],color=INK,lw=1.35)
    a.text(-2.51,2.16,"反射面",size=8.7)
    a.plot([-1.65,0,1.65],[0,2,0],color=BLUE,lw=1.25)
    a.plot([0,1.65],[2,4],ls="--",color=BLUE,lw=.95)
    a.plot([1.65,1.65],[0,4],ls=":",color=LIGHT,lw=.95)
    a.scatter([-1.65,1.65,0],[0,0,2],s=[25,22,15],c=[RUST,INK,BLUE],zorder=4)
    a.scatter(1.65,4,s=21,facecolor="white",edgecolor=BLUE,lw=.8,zorder=5)
    a.annotate("",(-2.29,1.96),(-2.29,.04),arrowprops=dict(arrowstyle="<->",lw=.65,color=GRAY))
    a.text(-2.50,.97,r"$d$",ha="center",size=11)
    for x,y,lab in [(-1.74,-.42,r"$T$"),(1.6,-.42,r"$R$"),(1.81,3.92,r"$R'$")]:
        a.text(x,y,lab,size=11)
    p=np.array([.13,2.58])
    b.set(xlim=(-2.95,3.0),ylim=(-.53,3.50))
    b.plot([-2.77,2.77],[0,0],color=GRAY,lw=.8)
    angle=np.linspace(0,np.pi,251)
    for tx,rx,col,ls,tag in [(-2.35,-.82,BLUE,"-","1"),(.69,2.2,RUST,"--","2")]:
        pos=np.array([tx,0]); rec=np.array([rx,0])
        major=(np.linalg.norm(p-pos)+np.linalg.norm(p-rec))/2
        minor=np.sqrt(major**2-((rx-tx)/2)**2)
        b.plot((tx+rx)/2+major*np.cos(angle),minor*np.sin(angle),lw=.95,color=col,ls=ls)
        b.plot([tx,p[0],rx],[0,p[1],0],color=col,lw=.75,alpha=.62)
        b.scatter(tx,0,s=26,color=col,marker="^",zorder=3)
        b.scatter(rx,0,s=21,facecolor="white",edgecolor=col,lw=.75,zorder=3)
        b.text((tx+rx)/2,-.38,"阵位 "+tag,ha="center",color=col,size=8.5)
    b.scatter(*p,s=29,color=INK,zorder=5)
    b.text(p[0]+.15,p[1]+.1,r"$P$",size=11)
    b.text(-2.73,3.23,"实线与虚线分别为两阵位的等走时曲线",size=8.15)
    finish(fig,output,"reflection_geometry.pdf")


def phase_example(output):
    fig,(a,b)=plt.subplots(1,2,figsize=(7.10,2.26),gridspec_kw={"width_ratios":[1.16,1]})
    fig.subplots_adjust(left=.092,bottom=.25,right=.97,top=.80,wspace=.30)
    panel(fig,.07,.928,"a","包络圈定载波周期")
    panel(fig,.573,.928,"b","在这个周期内细化")
    tau0=0.0
    approx=.105
    ts=np.linspace(-.84,.84,1000)
    env=np.abs(np.sinc(1.4*(ts-tau0)))
    radio=env*np.cos(2*np.pi*3*(ts-tau0))
    a.plot(ts,radio,color=BLUE,lw=1.15)
    a.plot(ts,env,c=INK,lw=.85,ls="--")
    a.plot(ts,-env,c=INK,lw=.85,ls="--")
    a.axvspan(-1/6,1/6,color="#e8eef4",zorder=0)
    a.axvline(approx,color=RUST,lw=1.0,ls=":")
    a.set(xlim=(-.82,.82),ylim=(-1.1,1.15),xticks=[-.8,-.4,0,.4,.8],
          yticks=[-1,0,1],ylabel="归一化相关值",xlabel="相对时延 (ns)")
    # In this illustration the carrier phase is unwrapped within the selected cycle.
    zs=np.linspace(-1/6,1/6,300)
    b.plot(zs,2*np.pi*3*zs,c=BLUE,lw=1.3)
    b.axhline(0,ls="--",c=LIGHT,lw=.75)
    b.plot([0,approx],[0,2*np.pi*3*approx],"o",color=RUST,ms=4.1)
    b.plot([approx,approx],[-np.pi,2*np.pi*3*approx],c=RUST,lw=.9,ls=":")
    b.annotate("粗估",xy=(approx,2*np.pi*3*approx),xytext=(.041,2.68),size=8.7,
               ha="center",arrowprops=dict(arrowstyle="-",lw=.65,color=GRAY))
    b.annotate("细化",xy=(0,0),xytext=(-.072,.87),size=8.7,
               ha="center",arrowprops=dict(arrowstyle="-",lw=.65,color=GRAY))
    b.set(xlim=(-1/6,1/6),ylim=(-np.pi,np.pi),yticks=[-np.pi,0,np.pi],
          yticklabels=["-π","0","π"],xticks=[-.15,0,.15],
          xlabel="相对时延 (ns)",ylabel="展开相位 (rad)")
    finish(fig,output,"range_phase.pdf")


def wall_profiles(output):
    with np.load(Q2/"sections.npz") as base, np.load(REVIEW/"二维主行成像.npz") as revised:
        x,y=base["x"],base["y"]
        imgs=(base["holdout_before"],base["holdout_gain_only"],revised["holdout_half_DAX"])
        ref=max(img.max() for img in imgs)
        fig=plt.figure(figsize=(7.10,3.65))
        names=("无增益","仅距离增益","完整增强")
        columns=(.090,.286,.482)
        for j,(left,name,z) in enumerate(zip(columns,names,imgs)):
            a=fig.add_axes([left,.246,.173,.634])
            im=map_view(a,x,y,relative_db(z,ref))
            a.set(xlim=(-20,140),ylim=(0,250),xticks=[0,60,120],yticks=[0,50,100,150,200,250])
            if j==0:
                a.set_ylabel("纵深 y (cm)",labelpad=2)
            else:
                a.tick_params(axis="y",left=False,labelleft=False)
            panel(fig,left,.936,"abc"[j],name)
        scale(fig,im,fig.add_axes([.122,.105,.497,.035]),[-35,-25,-15,-5,0],
              "相对幅度 (dB)，三图共用基准",orientation="horizontal")
        fig.text(.374,.18,"扫描方向 x (cm)",ha="center",size=8.8)
        a=fig.add_axes([.724,.246,.241,.634])
        for z,c,ls,lab in zip(imgs,(GRAY,RUST,BLUE),("--",":","-"),names):
            log=relative_db(z.mean(axis=0),ref)
            a.plot(log,y,color=c,ls=ls,lw=1.14,label=lab)
        for dep in (166,204):
            i=int(np.flatnonzero(y==dep).item())
            xpeak=relative_db(imgs[-1].mean(axis=0),ref)[i]
            a.axhline(dep,color=LIGHT,lw=.7,ls=":",zorder=0)
            a.scatter(xpeak,dep,s=18,facecolor=BLUE,edgecolor="white",lw=.6,zorder=5)
        a.text(-43,206,"204 cm",va="bottom",size=8.2)
        a.text(-43,168,"166 cm",va="bottom",size=8.2)
        a.set(xlim=(-44,1),ylim=(0,250),yticks=[0,50,100,150,200,250],xticks=[-40,-20,0],
              xlabel="横向平均幅度 (dB)")
        a.tick_params(axis="y",left=False,labelleft=False)
        a.legend(loc="lower center",bbox_to_anchor=(.53,-.35),ncol=1,handlelength=1.6,
                 borderaxespad=0.,labelspacing=.22,fontsize=7.7)
        panel(fig,.719,.936,"d","横向平均剖面")
        finish(fig,output,"q2_sections.pdf")


def wall_shadow(output):
    fit=json.loads((Q2/"summary.json").read_text())
    ranges={r["model"]:r for r in records(OPEN/"论文图文/主图缺口评分.csv") if r["image"]=="half_DAX"}
    fig=plt.figure(figsize=(7.10,2.89))
    geo=fig.add_axes([.092,.18,.396,.64])
    b=fig.add_axes([.626,.18,.338,.64])
    with np.load(REVIEW/"二维主行成像.npz") as m:
        x=m["x"]
        geo.add_patch(Polygon([[25,37],[106,56],[106,205],[25,205]],closed=True,
                              facecolor="#e9eef4",edgecolor="none",zorder=0))
        geo.plot([25,106],[37,56],color=INK,lw=.8,ls="--",label="题面前缘")
        for key,col,label in (("front",RUST,"前墙 A"),("rear",BLUE,"后墙 B")):
            y=fit[key]["y_at_60_cm"]+fit[key]["slope"]*(x-60)
            has=m["holdout_half_DAX_"+key]
            geo.plot(x,y,ls=":",color=GRAY,lw=.75)
            geo.scatter(x[has],y[has],s=6,marker="s",lw=0,c=col,zorder=4)
            geo.text(-19,fit[key]["y_at_60_cm"]+9,label,size=8.7,color=col)
        geo.scatter(np.arange(-20,141,5),np.zeros(33),s=5,c=GRAY,zorder=3)
        geo.text(-19,9,"扫描轨迹",size=8.0,color=GRAY)
    geo.text(65,125,"前缘投影",color=BLUE,ha="center",size=8.2)
    geo.set(xlim=(-23,144),ylim=(-5,232),xticks=[-20,20,60,100,140],yticks=[0,50,100,150,200],
            xlabel="扫描方向 x (cm)",ylabel="纵深 y (cm)")
    kinds=[("实测缺口",None),("题面前缘","diagram front edge"),("双程射线","diagram rays"),
           ("回波估端点","front_ray")]
    for j,(name,key) in enumerate(kinds):
        result=ranges[key or "diagram rays"]
        form=result["predicted_cm"] if key else result["gap_cm"]
        lo,hi=map(int,form.split(".."))
        b.plot([lo,hi],[j,j],c=BLUE if not key else GRAY,lw=1.45)
        b.scatter([lo,hi],[j,j],c=BLUE if not key else GRAY,s=15,zorder=4)
        b.text((lo+hi)/2,j-.13,f"{lo} 至 {hi} cm",va="bottom",ha="center",size=8.2)
    b.set(xlim=(-23,144),ylim=(3.5,-.63),xticks=[-20,20,60,100,140],yticks=range(4),
          yticklabels=[name for name,_ in kinds],xlabel="扫描方向 x (cm)")
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y",length=0,pad=3)
    panel(fig,.075,.92,"a","拟合墙线与留出图中的可见列")
    panel(fig,.615,.92,"b","后墙缺口范围")
    finish(fig,output,"q2_shadow.pdf")


def neat_three_dimensions(ax, limits, ticks, aspect, elev, azim):
    ax.set(xlim=limits[0],ylim=limits[1],zlim=limits[2],
           xticks=ticks[0],yticks=ticks[1],zticks=ticks[2],
           xlabel=r"$x$ (cm)",ylabel=r"$y$ (cm)",zlabel=r"$z$ (cm)")
    ax.set_box_aspect(aspect,zoom=1.03)
    ax.view_init(elev=elev,azim=azim)
    ax.tick_params(pad=-2.8,labelsize=7.6)
    ax.grid(False)
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.labelpad=-5.4
        axis.line.set_color("#67717a")
        axis.line.set_linewidth(.6)
        axis.set_pane_color((1,1,1,0))


def wall_volume(output):
    model=json.loads((Q3/"wall_model.json").read_text())
    fig=plt.figure(figsize=(7.10,3.62))
    p=fig.add_axes([.03,.156,.468,.69], projection="3d",proj_type="ortho")
    bounds=((-20,140),(0,250),(20,80))
    neat_three_dimensions(p,bounds,([0,60,120],[0,100,200],[20,50,80]),(160,230,106),24,-49)
    with np.load(Q3/"wall_support.npz") as d:
        x,z=d["x"],d["z"]
        for i,(key,col,label) in enumerate((("A",RUST,"前墙 A"),("B",BLUE,"后墙 B"))):
            xx,zz=np.where(d[key+"_agreement"])
            center, slope, tilt=model[key]
            cells=[]
            for sx,sz in ((-1,-1),(1,-1),(1,1),(-1,1)):
                xc=np.clip(x[xx]+1.25*sx,*bounds[0])
                zc=np.clip(z[zz]+1.25*sz,*bounds[2])
                cells.append(np.column_stack((xc,center+slope*(xc-60)+tilt*(zc-54.5),zc)))
            p.add_collection3d(Poly3DCollection(np.stack(cells,axis=1),facecolors=col,
                                                  edgecolors="none",linewidth=0,zorder=4))
            q=fig.add_axes([.580,.593-i*.393,.374,.239])
            both=(d[key+"_train"].astype(int)+d[key+"_holdout"].astype(int)).T
            q.pcolormesh(x,z,both,shading="nearest",vmin=0,vmax=2,rasterized=True,
                         cmap=ListedColormap(["white","#c3cbd2",col]))
            q.set(xlim=bounds[0],ylim=bounds[2],yticks=[20,50,80],xticks=[-20,20,60,100,140],
                  ylabel="$z$ (cm)")
            q.spines[["top","right"]].set_visible(True)
            q.spines[["top","right"]].set_color(LIGHT)
            if i:
                q.set_xlabel("$x$ (cm)")
            else:
                q.tick_params(axis="x",labelbottom=False)
            panel(fig,.558,.871-i*.391,"bc"[i],label+"展开")
    panel(fig,.038,.917,"a","两组阵位均支持的墙面")
    handles=[Line2D([0],[0],ls="",marker="s",color=c,ms=6,label=lab)
             for c,lab in ((RUST,"前墙，共同可见"),(BLUE,"后墙，共同可见"),("#c3cbd2","仅一组可见"))]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.51,.008),ncol=3,
               handletextpad=.23,columnspacing=1.2,borderaxespad=.2)
    finish(fig,output,"q3_wall.png")


def metal_volume(output):
    fig=plt.figure(figsize=(7.10,3.58))
    p=fig.add_axes([.010,.195,.329,.637])
    photo=photo_from_problem(9)
    p.imshow(photo)
    p.axis("off")
    ps=json.loads((OPEN/"实景照片量测/照片选点.json").read_text())
    corner=np.asarray(ps["side_corners_row_col_uv"])[:,2:]
    p.scatter(*corner.T,facecolors="none",edgecolors="white",s=8,linewidths=.54)
    marks=np.asarray(ps["side_upright_base_centroid_and_shovel_footprint_reference"])
    for (u,v),target in zip(marks,"12"):
        p.scatter(u,v,s=18,facecolors="#f4d375",edgecolors="#28252a",lw=.55)
        p.annotate(target,(u,v),xytext=((-7,8) if target=="1" else (8,-11)),
                   textcoords="offset points",color="white",size=8.8,weight="bold",
                   arrowprops=dict(arrowstyle="-",color="white",lw=.7))
    fig.text(.018,.142,"1  柱底板\n2  铲支撑砖",size=8.6,linespacing=1.4)
    bounds=((0,130),(0,250),(20,80))
    coords=json.loads((Q3/"metal_coordinates.json").read_text())
    with np.load(Q3/"metal_primary.npz") as d:
        a=fig.add_axes([.332,.179,.348,.64],projection="3d",proj_type="ortho")
        neat_three_dimensions(a,bounds,([0,100],[0,100,200],[20,50,80]),(130,235,103),25,-53)
        a.set_zlabel("")
        fig.text(.672,.772,"z (cm)",size=8.7,ha="right")
        all_amp=relative_db(d["all_soft"],d["all_soft"].max())
        ix,iy,iz=np.where(all_amp>=-12)
        a.scatter(d["x"][ix],d["y"][iy],d["z"][iz],c=all_amp[ix,iy,iz],cmap=RADAR,
                  vmin=-30,vmax=0,linewidth=0,s=3.6,depthshade=False,alpha=.75)
        b=fig.add_axes([.758,.18,.165,.65])
        vol=d["holdout_soft"]
        pm=map_view(b,d["x"],d["y"],relative_db(vol.max(axis=2),vol.max()),-30)
        b.set(xlim=bounds[0],ylim=bounds[1],xticks=[0,65,130],yticks=[0,100,200,250],
              xlabel="$x$ (cm)",ylabel="$y$ (cm)")
        b.tick_params(labelsize=7.4)
        for k,name,delta in (("late","晚到峰",(4,-10)),("middle","柱",(9,-4)),("near","铲",(-14,6))):
            x,y,_=coords[k]["holdout"]
            b.scatter(x,y,s=24,marker="o",facecolor="none",edgecolor="white",lw=.75)
            b.annotate(name,(x,y),xytext=delta,textcoords="offset points",size=8.3,color="white")
        scale(fig,pm,fig.add_axes([.936,.18,.012,.65]),[-30,-20,-10,0],"相对幅度 (dB)")
    for xx,t,lab in ((.013,"a","现场参照点"),(.354,"b","27 阵位三维聚焦"),(.718,"c","9 阵位俯视投影")):
        panel(fig,xx,.916,t,lab)
    finish(fig,output,"q3_photo.png")


def late_paths(output):
    fig=plt.figure(figsize=(7.10,3.34))
    # The diagram shows one of the two reciprocal folded paths in the horizontal plane.
    a=fig.add_axes([.057,.140,.432,.70],xlim=(-.13,4.11),ylim=(-.57,3.35))
    a.axis("off")
    tx=np.array([.35,0]);rx=np.array([2.87,0]);p=np.array([2.10,2.31]);q=np.array([1.10,1.45])
    wall=2.95
    im=np.array([q[0],2*wall-q[1]])
    hit=tx+(im-tx)*(wall-tx[1])/(im[1]-tx[1])
    a.plot([0,3.79],[wall,wall],c=GRAY,lw=1.1)
    a.plot([0,3.79],[0,0],c=LIGHT,lw=.9)
    a.text(2.60,3.10,"墙面",size=8.9)
    for path,col,ls in ((np.stack([tx,p,rx]),BLUE,"-"),(np.stack([tx,hit,q,rx]),RUST,"--")):
        a.plot(*path.T,c=col,lw=1.35,ls=ls)
    a.scatter(*p,s=31,facecolor=BLUE,zorder=4)
    a.scatter(*q,s=31,facecolor=RUST,zorder=4)
    a.scatter(*hit,s=17,facecolor="white",edgecolor=RUST,zorder=4,lw=.85)
    a.scatter(*tx,s=23,marker="^",facecolor=INK,zorder=4)
    a.scatter(*rx,s=23,marker="o",facecolor="white",edgecolor=INK,zorder=4,lw=.8)
    a.text(tx[0],-.23,r"$T$",size=10,ha="center")
    a.text(rx[0],-.23,r"$R$",size=10,ha="center")
    a.text(p[0]+.10,p[1],"晚到点",size=8.7,color=BLUE)
    a.text(q[0]-.12,q[1]+.035,"柱",size=8.7,color=RUST,ha="right")
    a.text(.04,-.49,"实线  局部散射     虚线  墙–柱折返",size=8.4)
    b=fig.add_axes([.679,.19,.274,.603])
    data=records(REVIEW/"三维波形预测.csv")
    v={x["model"]:float(x["relative_mse"]) for x in data
       if x["input"]=="real" and x["train_static"]=="1" and x["group"]=="all"}
    keys=["plane","plane+folded","plane+point","plane+folded+point"]
    colors=[GRAY,RUST,BLUE,TEAL]
    for i,(k,c) in enumerate(zip(keys,colors)):
        score=v[k]
        b.hlines(i,.43,score,color=LIGHT,lw=1.1)
        b.plot(score,i,"o",color=c,ms=5.5)
        b.text(score+.008,i,f"{score:.3f}",size=8.5,va="center")
    b.set(xlim=(.43,.665),ylim=(3.47,-.47),xticks=[.45,.50,.55,.60,.65],yticks=range(4),
          yticklabels=["仅平面","平面＋折返","平面＋局部点","平面＋折返＋局部点"],
          xlabel="留出波形归一化均方误差")
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y",length=0)
    panel(fig,.039,.913,"a","两种晚到路径示意")
    panel(fig,.586,.913,"b","9 个留出阵位的预测误差")
    finish(fig,output,"late_paths.pdf")


def fresnel(output):
    fig=plt.figure(figsize=(7.10,2.90))
    with np.load(RUN/"独立实测对标/结果/FTD_N18_maps.npz") as d:
        x,y=d["x"]*1000,d["y"]*1000
        for i,(left,k,label) in enumerate(zip((.075,.344,.691),("truth","network","soft"),
                             ("试件材料参照","学习式介电反演","温和相干聚焦"))):
            a=fig.add_axes([left,.207,.235,.637])
            if k=="soft":
                z=relative_db(d[k],np.abs(d[k]).max())
                amp=a.pcolormesh(x,y,z,vmin=-25,vmax=0,cmap=RADAR,shading="nearest",rasterized=True)
            else:
                er=a.pcolormesh(x,y,d[k],vmin=1,vmax=3.1,cmap="viridis",shading="nearest",rasterized=True)
            a.set(xlim=(float(x.min()),float(x.max())),ylim=(float(y.min()),float(y.max())),xticks=[-50,0,50],yticks=[-50,0,50],
                  xlabel="$x$ (mm)")
            a.set_aspect("equal")
            if i==0:
                a.set_ylabel("$y$ (mm)")
            else:
                a.tick_params(axis="y",left=False,labelleft=False)
            panel(fig,left-.008,.90,"abc"[i],label)
        scale(fig,er,fig.add_axes([.587,.240,.015,.545]),[1,2,3],"相对介电常数")
        scale(fig,amp,fig.add_axes([.938,.240,.015,.545]),[-25,-15,-5,0],"相对幅度 (dB)")
    finish(fig,output,"fresnel.pdf")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,default=PAPER/"图版")
    opts=cli.parse_args()
    opts.output.mkdir(parents=True,exist_ok=True)
    for make in (overview,array_geometry,reflection,phase_example,wall_profiles,
                 wall_shadow,wall_volume,metal_volume,late_paths,fresnel):
        make(opts.output)
