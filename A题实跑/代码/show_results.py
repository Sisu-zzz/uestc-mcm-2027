"""Plot calibrated volumes, held-out observations, and antenna-aperture comparisons."""
import argparse
import csv
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter
from scipy.stats import theilslopes


def plotting_style():
    font = Path('/System/Library/Fonts/Hiragino Sans GB.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    else:
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans']
    plt.rcParams.update({'axes.unicode_minus':False,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.titlelocation':'left','font.size':10.5,
                         'figure.facecolor':'white','savefig.facecolor':'white'})


def peak_indices(field, x, y):
    projection=field.max(axis=2)
    ids=np.argwhere(projection==maximum_filter(projection,size=9))
    selected=[]
    for a,b in sorted(ids,key=lambda t:-projection[tuple(t)]):
        if all(np.hypot(x[a]-x[c],y[b]-y[d])>25 for c,d in selected):
            selected.append((a,b))
        if len(selected)==3:
            break
    return [(a,b,field[a,b].argmax()) for a,b in sorted(selected,key=lambda p:y[p[1]])]


def coordinates(inds,axes):
    return [[float(axis[i]) for axis,i in zip(axes,idx)] for idx in inds]


def peak_near(field, xyz, axes):
    # Conditional check of the three peaks selected in the all-channel volume.
    x,y,z=axes
    xi=np.flatnonzero(abs(x-xyz[0])<=20)
    yi=np.flatnonzero(abs(y-xyz[1])<=20)
    tile=field[xi[:,None],yi[None,:],:]
    i,j,h=np.unravel_index(tile.argmax(),tile.shape)
    return [float(x[xi[i]]),float(y[yi[j]]),float(z[h])]


def metal_view(out, statement):
    q=np.load(out/'metal_volume.npz')
    x,y,z=axes=[q[k] for k in 'xyz']
    field=abs(q['coherent'])
    loc=peak_indices(field,x,y)
    xyz=coordinates(loc,axes)
    comparisons={k:[peak_near(abs(q[k]),p,axes) for p in xyz] for k in ('coherent0','coherent1','upper','lower')}
    # Full axial width inside the contiguous 3 dB lobe at each fixed horizontal peak.
    zwidth=[]
    for a,b,c in loc:
        use=field[a,b]>=field[a,b,c]*10**(-3/20)
        lo=hi=c
        while lo>0 and use[lo-1]:lo-=1
        while hi+1<len(z) and use[hi+1]:hi+=1
        zwidth.append([float(z[lo]),float(z[hi])])
    fig=plt.figure(figsize=(11,6.5),layout='constrained')
    gs=fig.add_gridspec(2,3,width_ratios=[1,1,1.37],height_ratios=[1,1])
    for i,(volume,title) in enumerate([(q['envelope'],'只叠加回波强度'),(field,'校准后按相位叠加')]):
        ax=fig.add_subplot(gs[:,i])
        proj=volume.max(axis=2)
        ax.pcolormesh(x,y,proj.T/proj.max(),shading='nearest',cmap='magma',vmin=0,vmax=1)
        ax.set(xlabel='横向 x (cm)',ylabel='纵深 y (cm)' if i==0 else '',aspect='equal',
               xlim=(0,130),ylim=(0,250),title=title)
        if i==1:
            for letter,(a,b,_) in zip('ABC',loc):
                ax.plot(x[a],y[b],'o',mfc='none',mec='white',ms=9)
                ax.annotate(letter,(x[a],y[b]),xytext=(9,5),textcoords='offset points',color='white',weight='bold')
    ax=fig.add_subplot(gs[0,2])
    with TemporaryDirectory() as temp:
        pref=Path(temp)/'photo'
        subprocess.run(['pdfimages','-f','9','-l','9',str(statement),str(pref)],check=True)
        photo=Image.open(sorted(Path(temp).glob('*.ppm'))[1])
        ax.imshow(photo.resize((600,450)))
    ax.axis('off')
    ax.set_title('题面图 7 · 正视，左柱右铲')
    ax=fig.add_subplot(gs[1,2])
    for (a,b,h),letter,color in zip(loc,'ABC',['#00777e','#bd530c','#7653a4']):
        trace=field[a,b]
        ax.plot(z,trace/trace.max(),color=color,label=f'{letter} · 峰值 {z[h]:g} cm',lw=2)
    ax.set(xlabel='离地高度 z (cm)',ylabel='各自峰值归一化',xlim=(20,80),ylim=(0,1.08),
           title='固定亮斑位置，沿高度取剖面')
    ax.grid(alpha=.15); ax.legend(fontsize=8,loc='lower center',ncol=1)
    fig.suptitle('金属场景 · 27 个阵位，63 路接收，2.5 cm 网格',fontsize=16,weight='bold')
    fig.savefig(out/'金属目标实测.png',dpi=155);plt.close(fig)
    return {'all_xyz_cm':xyz,'checks_xyz_cm':comparisons,'axial_3dB_interval_cm':zwidth}


def walls_view(out):
    q=np.load(out/'walls_volume.npz')
    x,y,z=[q[k] for k in 'xyz']
    field=abs(q['coherent'])
    gain=1+(np.clip(y,5,225)/70)**1.6
    display=field*gain[None,:,None]
    scale=display.max()
    fig,axs=plt.subplots(1,3,figsize=(8.8,5.65),sharey=True,layout='constrained')
    for ax,height in zip(axs,[30,55,75]):
        cut=display[:,:,np.argmin(abs(z-height))]
        im=ax.pcolormesh(x,y,20*np.log10(np.maximum(cut.T/scale,1e-7)),shading='nearest',
                         cmap='magma',vmin=-31,vmax=0)
        ax.plot([25,106],[37,56],color='#7df1f0',ls='--',lw=.9)
        ax.axhline(200,color='#7df1f0',ls='--',lw=.9)
        ax.set(title=f'离地 {height} cm',xlabel='横向 x (cm)',aspect='equal',xlim=(-20,140),ylim=(0,250))
    axs[0].set_ylabel('纵深 y (cm)')
    fig.colorbar(im,ax=axs.tolist(),shrink=.68,label='相对幅度 (dB)')
    fig.suptitle('墙体三维切片 · 同一增益和色标，虚线为题面前表面',fontsize=14,weight='bold')
    fig.savefig(out/'墙体三维切片.png',dpi=165);plt.close(fig)
    # In the central slice, evaluate the depth ridge using the supplied geometry only for assessment.
    cut=field[:,:,np.argmin(abs(z-55))]
    xf=(x>=25)&(x<=105); yf=np.flatnonzero((y>=25)&(y<=80))
    front=y[yf[np.argmax(cut[xf][:,yf],axis=1)]]
    xr=(x>=-15)&(x<=135); yr=np.flatnonzero((y>=180)&(y<=220))
    rear=y[yr[np.argmax(cut[xr][:,yr],axis=1)]]
    straight=37+(x[xf]-25)*19/81
    row = q['row2_profile']
    adjusted = row * gain[None, :]
    common = max(row.max(), adjusted.max())
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 5.1), sharey=True, layout='constrained')
    contrast = []
    depths = []
    for ax, values, label in zip(axs, [row, adjusted], ['空场扣除后', '再施加距离增益']):
        prof = values.mean(axis=0)
        rear_gate = np.flatnonzero((y >= 185) & (y <= 215))
        rear_peak = prof[rear_gate].max()
        near_peak = prof[(y >= 28) & (y <= 83)].max()
        clutter = prof[(y >= 140) & (y <= 175)].max()
        contrast.append([float(20*np.log10(rear_peak / near_peak)), float(20*np.log10(rear_peak/clutter))])
        depths.append(float(y[rear_gate[prof[rear_gate].argmax()]]))
        im = ax.pcolormesh(x, y, 20*np.log10(np.maximum(values.T/common, 1e-7)), cmap='magma', vmin=-33, vmax=0, shading='nearest')
        ax.plot([25,106], [37,56], color='#7df1f0', lw=.85, ls='--')
        ax.axhline(200, color='#7df1f0', lw=.85, ls='--')
        ax.set(xlabel='横向 x (cm)', ylim=(0,250), xlim=(-20,140), aspect='equal', title=label)
    axs[0].set_ylabel('纵深 y (cm)')
    fig.colorbar(im, ax=axs.tolist(), shrink=.65, label='相对幅度 (dB)')
    fig.suptitle('第 2 行二维剖面 · 同一色标，离地 68.5 cm', fontsize=13, weight='bold')
    fig.savefig(out/'单行增益对照.png', dpi=160)
    plt.close(fig)
    return {'row2_before_after_rear_peak_cm':depths, 'row2_before_after_db_rear_over_front_and_clutter':contrast, 'slice_z_cm':55,'front_angle_degrees':float(np.degrees(np.arctan(theilslopes(front,x[xf]).slope))),
            'median_front_absolute_deviation_from_fig5_cm':float(np.median(abs(front-straight))),
            'rear_ridge_quantiles_cm':np.percentile(rear,[10,50,90]).tolist()}


def calibration_view(out):
    example=np.load(out/'calibration_example.npz')
    scores=json.loads((out/'calibration_scores.json').read_text())
    fig,axs=plt.subplots(2,2,figsize=(10.6,6.8),layout='constrained')
    mask=example['band']; f=example['frequency']
    colors=['#595d66','#bc5325','#007a78']
    raw,after=example['raw'],example['corrected']
    for i,(item,color,label) in enumerate(zip([raw[0],raw[1],after[1]],colors,['参考通道','校准前','校准后'])):
        pulse=np.fft.ifft(item*mask)
        if i==0: scale=max(abs(pulse))
        axis=(np.arange(pulse.size)-64)/4
        axs[0,0].plot(axis,pulse.real/scale,lw=1.5,color=color,label=label)
    axs[0,0].set(xlim=(-3.5,2.5),title='48 cm 金属板 · 几何补偿后的压缩波形',xlabel='相对时延 (ns)',ylabel='实部 / 参考峰值')
    axs[0,0].legend(ncol=3,fontsize=8)
    for spec,label,color in [(raw,'校准前',colors[1]),(after,'校准后',colors[2])]:
        ratio=spec[1,mask]/spec[0,mask]
        axs[0,1].plot(f,20*np.log10(abs(ratio)),color=color,label=label)
        axs[1,0].plot(f,np.angle(ratio,deg=True),'.',color=color,ms=3.5)
    for ax in [axs[0,1],axs[1,0]]:
        ax.axhline(0,color='#999',ls=':',lw=1)
        ax.axvspan(.55,1.45,color='#668fa8',alpha=.09)
        ax.set_xlabel('数字参考频率 (GHz)')
    axs[0,1].set(title='同一对通道 · 幅度差',ylabel='相对参考通道 (dB)')
    axs[1,0].set(title='同一对通道 · 相位差',ylabel='相对参考通道 (°)',ylim=(-185,185))
    with (out/'held_out_ranges.csv').open(encoding='utf-8-sig') as fobj: rows=list(csv.DictReader(fobj))
    ax=axs[1,1]
    for index,(name,label) in enumerate([('墙体数据','墙体'),('金属板数据','金属板')]):
        rr=[r for r in rows if r['material']==name]
        ax.scatter([int(r['group'])+(.16 if index else -.16) for r in rr],
                   [float(r['equalized_cm'])-float(r['label_cm']) for r in rr],
                   color=[colors[2],colors[1]][index],label=label,s=30)
    ax.axhline(0,ls=':',color='#777')
    ax.set(title='20 组留出数据 · 逐组测距误差',xlabel='采集组号',ylabel='预测减标签 (cm)',xticks=range(2,21,2))
    ax.legend(ncol=2,fontsize=8)
    for ax in axs.flat:ax.grid(alpha=.14)
    fig.suptitle('通道校准与测距 · 阴影为误差统计频带',fontsize=15,weight='bold')
    fig.savefig(out/'校准与测距.png',dpi=150);plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('results',type=Path)
    parser.add_argument('statement',type=Path)
    args=parser.parse_args()
    plotting_style()
    out=args.results
    metrics={'metal':metal_view(out,args.statement),'walls':walls_view(out)}
    calibration_view(out)
    (out/'image_scores.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(metrics,ensure_ascii=False))


if __name__=='__main__':
    main()
