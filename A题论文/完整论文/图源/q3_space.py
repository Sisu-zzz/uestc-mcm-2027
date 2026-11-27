"""由本题的冻结体数据、相机标点和九站分组表生成空间成像图版。"""
import csv
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image

PAPER = Path(__file__).resolve().parents[1]
PROJECT = PAPER.parents[1]
RESULT = PROJECT / "A题实跑/问题三/结果"
OPEN = PROJECT / "A题开放探索"
OUT = PAPER / "图版"
TEAL, ORANGE, INK = "#136E71", "#AC582F", "#202C33"
SLATE, PALE, SILVER = "#426B94", "#F5F7F6", "#B3BEBE"
plt.rcParams.update({"font.family":["PingFang SC","DejaVu Sans"],"font.size":9.5,
                     "axes.labelcolor":INK,"text.color":INK,"axes.edgecolor":"#91A09F",
                     "axes.linewidth":.65,"axes.spines.right":False,"axes.spines.top":False,
                     "xtick.color":"#3F4B50","ytick.color":"#3F4B50","xtick.major.size":3,
                     "ytick.major.size":3,"pdf.fonttype":42,"axes.unicode_minus":False})

def panel(ax, tag, label):
    ax.set_title(f"({tag})  {label}",loc="left",fontsize=10.7,fontweight="semibold",pad=7)

def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def finish(fig, stem):
    fig.savefig(OUT / f"q3_{stem}.png",dpi=340,bbox_inches="tight",pad_inches=.06)
    plt.close(fig)

def walls():
    data=np.load(RESULT / "wall_support.npz")
    planes=json.loads((RESULT / "wall_model.json").read_text())
    x,z=data["x"],data["z"]
    fig=plt.figure(figsize=(7.3,3.45))
    gs=fig.add_gridspec(2,2,width_ratios=[1.18,1],wspace=.12,hspace=.56,
                        left=.015,right=.986,bottom=.15,top=.90)
    a=fig.add_subplot(gs[:,0],projection="3d")
    for i,(key,col,title) in enumerate([("A",TEAL,"前墙 A"),("B",SLATE,"后墙 B")]):
        mask=data[key+"_agreement"];ix,iz=np.where(mask)
        xc=x[ix];zc=z[iz];b,slope,tilt=planes[key]
        corners=[]
        for dx,dz in [(-1.25,-1.25),(1.25,-1.25),(1.25,1.25),(-1.25,1.25)]:
            xx=np.clip(xc+dx,x.min(),x.max());zz=np.clip(zc+dz,z.min(),z.max())
            yy=b+slope*(xx-60)+tilt*(zz-54.5)
            corners.append(np.column_stack((xx,yy,zz)))
        a.add_collection3d(Poly3DCollection(np.stack(corners,axis=1),
                                    facecolors=col,edgecolors=col,linewidth=.2))
        h=fig.add_subplot(gs[i,1])
        v=(data[key+"_train"].astype(int)+data[key+"_holdout"].astype(int)).T
        h.pcolormesh(x,z,v,cmap=ListedColormap([PALE,SILVER,col]),vmin=0,vmax=2,shading="nearest",rasterized=True)
        h.set(xlim=(-20,140),ylim=(20,80),yticks=[20,50,80],ylabel="高度 z / cm",
              xticks=[-20,20,60,100,140])
        panel(h,"bc"[i],title+"展开图")
        if i==1:h.set_xlabel("扫描方向 x / cm")
        else:h.tick_params(labelbottom=False)
    a.set(xlim=(-20,140),ylim=(0,250),zlim=(20,80),xticks=[0,60,120],
          yticks=[0,100,200],zticks=[20,50,80],xlabel="x / cm",ylabel="y / cm",zlabel="z / cm")
    a.set_box_aspect((160,250,70),zoom=1.02);a.view_init(elev=24,azim=-56)
    a.tick_params(labelsize=8,pad=0);a.xaxis.labelpad=-2;a.yaxis.labelpad=1;a.zaxis.labelpad=-3
    for axis in [a.xaxis,a.yaxis,a.zaxis]:
        axis.set_pane_color((.97,.98,.98,1));axis._axinfo["grid"]["color"]=(.78,.81,.82,1)
        axis._axinfo["grid"]["linewidth"]=.4
    a.set_title("(a)  两组阵位共同支持的面片",loc="left",fontsize=10.7,fontweight="semibold",pad=0)
    fig.legend(handles=[Patch(color=TEAL,label="前墙共同可见"),Patch(color=SLATE,label="后墙共同可见"),
                        Patch(color=SILVER,label="仅一组可见")],loc="lower center",bbox_to_anchor=(.46,-.016),
               frameon=False,ncol=3,handlelength=1,columnspacing=1.3,fontsize=8.7)
    finish(fig,"wall")

def metals():
    chosen=json.loads((OPEN/"实景照片量测/照片选点.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        pdf,=(PROJECT/"竞赛题目").glob("A*/*.pdf")
        subprocess.run(["pdfimages","-f","9","-l","9","-j",str(pdf),str(Path(tmp)/"ref")],check=True)
        photo=np.asarray(Image.open(Path(tmp)/"ref-000.ppm")).copy()
    co=json.loads((RESULT/"metal_coordinates.json").read_text())
    d=np.load(RESULT/"metal_primary.npz");vol=d["holdout_soft"]
    plane=20*np.log10(np.maximum(vol.max(axis=2).T/vol.max(),1e-9))
    fig=plt.figure(figsize=(7.35,3.04))
    g=fig.add_gridspec(1,4,width_ratios=[1.38,1.22,.85,.045],wspace=.24,left=.007,right=.945,top=.89,bottom=.16)
    h=fig.add_subplot(g[0]);h.imshow(photo)
    corners=np.asarray(chosen["side_corners_row_col_uv"])[:,2:]
    h.scatter(*corners.T,facecolors="none",edgecolor="#81F9F5",s=10,linewidths=.7)
    refs=np.asarray(chosen["side_upright_base_centroid_and_shovel_footprint_reference"])
    for (u,v),name,where in zip(refs,["柱底板","铲支撑砖"],[(280,1000),(870,895)]):
        h.plot(u,v,'o',mec='white',mew=1.1,mfc=ORANGE,ms=4)
        h.annotate(name,(u,v),where,color="white",fontsize=9,ha="center",
                   bbox=dict(boxstyle="round,pad=.17",fc="#253338",ec="none",alpha=.83),
                   arrowprops=dict(arrowstyle="-",color="white",linewidth=.9))
    h.set_axis_off();panel(h,"a","地面参照与阵列角点")
    a=fig.add_subplot(g[1],projection="3d")
    all_amp=d['all_soft'];db=20*np.log10(np.maximum(all_amp/all_amp.max(),1e-12))
    ix,iy,iz=np.where(db>=-12)
    art=a.scatter(d['x'][ix],d['y'][iy],d['z'][iz],c=db[ix,iy,iz],cmap="magma",
                  vmin=-18,vmax=5,s=5,alpha=.65,linewidth=0,depthshade=False)
    a.view_init(elev=22,azim=-48);a.set_box_aspect((130,250,82),zoom=.94)
    a.set(xlim=(0,130),ylim=(0,250),zlim=(20,80),xticks=[0,100],yticks=[0,100,200],
          zticks=[20,50,80],xlabel="x",ylabel="y",zlabel="")
    a.text(130,250,86,"z",fontsize=8)
    a.tick_params(labelsize=7.5,pad=-2)
    for axis in (a.xaxis,a.yaxis,a.zaxis):
        axis.labelpad=-6;axis.set_pane_color((.97,.98,.98,1));axis._axinfo["grid"]["linewidth"]=.4
    a.set_title("(b)  三维强反射",loc="left",pad=2,fontsize=10.7,fontweight="semibold")
    b=fig.add_subplot(g[2]);im=b.pcolormesh(d['x'],d['y'],plane,cmap="magma",vmin=-30,vmax=0,
                                             shading="nearest",rasterized=True)
    b.set(xlim=(0,130),ylim=(0,250),xlabel="x / cm",ylabel="y / cm",xticks=[0,65,130],yticks=[0,50,100,150,200,250])
    for k,name,offset in [("late","晚到峰",(11,8)),("middle","柱",(13,1)),("near","铲",(-10,16))]:
        xx,yy,_=co[k]['holdout']
        b.scatter(xx,yy,marker='o',s=27,facecolors='none',edgecolors='white',linewidths=.8)
        b.annotate(name,(xx,yy),xytext=offset,textcoords='offset points',ha='center',color='white',fontsize=9.5)
    b.set_aspect("equal");panel(b,"c","九站俯视图")
    b.set_ylabel("y / cm",loc="top",labelpad=-1)
    for item,tag,txt in ((h,"a","地面参照与阵列角点"),(a,"b","全阵位三维强反射"),(b,"c","九站俯视图")):
        item.set_title("",loc="left");fig.text(item.get_position().x0,.94,f"({tag})  {txt}",fontsize=10.5,fontweight="semibold")
    color=fig.colorbar(im,cax=fig.add_subplot(g[3]),ticks=[-30,-20,-10,0]);color.set_label("相对幅度 / dB",labelpad=2)
    finish(fig,"photo")

def heights():
    table=rows(RESULT/"metal_vertical_psf.csv")
    obs=rows(OPEN/"孔径覆盖复核/目标归属与排名.csv")
    index={(r['group'],r['target']):float(r['z']) for r in obs if r['domain']=='official' and r['method']=='soft'}
    fig,ax=plt.subplots(1,3,figsize=(7.4,2.75),gridspec_kw={'width_ratios':[1,1,1.13]})
    fig.subplots_adjust(left=.084,right=.98,top=.82,bottom=.24,wspace=.36)
    for i,(key,kind,color) in enumerate([('near','铲',ORANGE),('middle','柱',TEAL)]):
        selected=[r for r in table if r['candidate']==key];zz=[float(r['z_cm']) for r in selected]
        for column,ls,lab in [('measured_db','-','实测'),('ideal_point_db','--','理想点')]:
            ax[i].plot(zz,[float(r[column]) for r in selected],ls=ls,c=color if ls=='-' else INK,label=lab,lw=1.7 if ls=='-' else 1.1)
        ax[i].axhline(-3,c='#9EA8AB',lw=.7,ls=':');ax[i].set(xlim=(20,80),ylim=(-16,1),xticks=[20,40,60,80],
                       yticks=[-15,-10,-5,0],xlabel='高度 z / cm');ax[i].grid(axis='y',alpha=.15)
        if i==0:ax[i].set_ylabel('相对幅度 / dB')
        else:ax[i].tick_params(labelleft=False)
        panel(ax[i],'ab'[i],kind+'的垂向响应')
    ax[0].legend(frameon=False,handlelength=1.5,fontsize=8,loc='lower center')
    labels=['交错 1','交错 2','交错 3','连续左','连续中','连续右']
    groups=['interlace1','interlace2','interlace3','left9','middle9','right9']
    h=ax[2]
    for target,kind,col,mark in [('spade','铲',ORANGE,'o'),('column','柱',TEAL,'D')]:
        h.scatter([index[g,target] for g in groups],np.arange(6)+(-.11 if target=='spade' else .11),
                  s=26,c=col,marker=mark,label=kind,zorder=3)
    h.set(xlim=(20,55),ylim=(5.6,-.6),xticks=[20,30,40,50],yticks=range(6),yticklabels=labels,xlabel='主峰高度 / cm')
    h.tick_params(axis='y',labelsize=8,pad=1);h.grid(axis='x',alpha=.22);h.axhline(2.5,c='#ADB5B2',lw=.7)
    panel(h,'c','同为九个阵位');h.legend(loc='lower left',frameon=False,fontsize=8,handletextpad=.15)
    finish(fig,"height")

if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    walls()
    metals()
    heights()
