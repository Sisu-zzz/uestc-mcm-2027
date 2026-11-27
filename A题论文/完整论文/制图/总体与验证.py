"""绘制论文总览、测量参照扰动和独立实物图。数据来自项目冻结结果。"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
from matplotlib import colors
import numpy as np

paper=Path(__file__).resolve().parents[1]
root=paper.parents[1]
out=paper/'图版'
ink='#1c343e'; teal='#1f7481'; copper='#ad5936'; slate='#536977'
plt.rcParams.update({'font.family':['PingFang SC','DejaVu Sans'],'pdf.fonttype':42,'font.size':9,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':ink,
                     'axes.edgecolor':'#a1aeb2','xtick.color':slate,'ytick.color':slate,'text.color':ink})
def table(p):
    with (root/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def roadmap():
    fig = plt.figure(figsize=(7.2, 4.72), facecolor='white')
    canvas = fig.add_axes([0, 0, 1, 1], frameon=False)
    canvas.set(xlim=(0, 1), ylim=(0, 1))
    canvas.axis('off')
    blue = '#265e6e'
    ochre = '#905134'
    grey = '#58696f'
    lanes = [.167, .50, .833]
    edges = ['#bdd0d4', '#c7d4d2', '#d9cdc3']

    def arrow(start, end, color=grey, size=6.7):
        canvas.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=size,
                                         color=color, lw=.85, shrinkA=0, shrinkB=0))
    def card(x, y, width, height, fill, edge):
        canvas.add_patch(FancyBboxPatch((x, y), width, height,
                         boxstyle='round,pad=0.003,rounding_size=0.010',
                         facecolor=fill, edgecolor=edge, linewidth=.8))
    def label(x, y, value, size, color=ink, weight='normal'):
        canvas.text(x, y, value, ha='center', va='center', color=color, size=size,
                    weight=weight, linespacing=1.25)

    # The channel calibration derived from known planes is shared by the three tasks.
    card(.007, .866, .347, .113, '#f0f5f5', '#b7c9cd')
    label(.180, .948, '问题一的标定数据', 9.4, blue, 'bold')
    label(.180, .902, '已知垂距的墙、金属板及空场', 8.1)
    arrow((.362, .923), (.454, .923), blue, 8.4)
    card(.463, .866, .530, .113, '#e8f0f1', '#aac2c8')
    label(.728, .948, '逐通道校准', 9.4, blue, 'bold')
    label(.728, .902, '估计相对时延及幅相响应，建立空场参考', 8.1)
    canvas.plot([.728, .728], [.863, .834], color=blue, lw=.95)
    canvas.plot([lanes[0], lanes[-1]], [.834, .834], color=blue, lw=.95)
    for x in lanes:
        arrow((x, .834), (x, .804), blue)

    tasks = [
        ('问题一　平面测距', '墙体、金属板待测回波', '材料模板匹配与载波相位细化', '墙、板的阵面法向垂距',
         '按标称垂距检验', '20 组留出数据，MAE 0.325 cm'),
        ('问题二　二维墙线', '墙场第 2 接收行，33 个阵位', '剖面反投影、距离增益与子孔径加权', '前墙斜率、后墙深度及缺口',
         '同场阵位比较', '11 个留出阵位，后墙对比度 9.97 dB'),
        ('问题三　三维定位', '墙场与金属场，63 路接收', '体素聚焦、空间寻峰与墙面拟合', '两面墙及铲、柱的散射位置',
         '同场复核与独立试件', '金属场留出 9 站，另验 3 件公开试件')
    ]
    for i, (x, task) in enumerate(zip(lanes, tasks)):
        title, inputs, method, result, test, sample = task
        color = ochre if i == 2 else blue
        if i:
            canvas.plot([x-.1665, x-.1665], [.16,.785], color='#d7dfe0', lw=.85)
        label(x,.765,title,11.3,color,'bold')
        canvas.plot([x-.141,x+.141],[.727,.727],color=edges[i],lw=1.4)
        label(x,.685,inputs,8.2)
        arrow((x,.657),(x,.625),color)
        label(x,.595,method,8.05,color,'bold')
        arrow((x,.565),(x,.538),color)
        label(x,.240,result,8.7,ink,'bold')
        arrow((x,.211),(x,.161),color)
        card(x-.155, .014, .310, .132, '#f6f8f8' if i < 2 else '#faf7f3',edges[i])
        label(x,.103,test,9.0,color,'bold')
        label(x,.051,sample,7.65)

    # Bistatic reflection from a calibration plane (schematic, not measured intensities).
    path = fig.add_axes([.023,.302,.281,.220])
    path.set(xlim=(-.5,4.1),ylim=(-1.35,1.35)); path.axis('off')
    path.plot([.30,.30],[-1.0,1.0],color=slate,lw=1.0)
    path.plot([3.37,3.37],[-.99,.99],color=ochre,lw=2.1)
    path.plot([.30,3.37,.30],[-.72,0,.72],color=teal,lw=1.45)
    for a,b in [((1.3,-.485),(2.22,-.269)),((2.22,.269),(1.3,.485))]:
        path.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',lw=.8,mutation_scale=8,color=teal))
    path.scatter([.30,.30],[-.72,.72],s=14,color=ink,zorder=5)
    path.plot([.30,3.37],[0,0],color=slate,lw=.70,ls=(0,(2,3)))
    path.text(.29,1.08,'接收',size=7.6,ha='center')
    path.text(.29,-1.22,'发射',size=7.6,ha='center')
    path.text(3.37,1.05,'平面',size=7.6,ha='center',color=ochre)
    path.text(1.64,-.04,r'$d$',size=8.8,ha='center')

    # Published half-strength profile: the same 11 positions as the detailed result.
    with np.load(root/'A题实跑/问题二/结果/sections.npz') as base, \
         np.load(root/'A题实跑/墙体与晚到回波复核/结果/二维主行成像.npz') as fixed:
        section = fixed['holdout_half_DAX']
        db = 20*np.log10(np.maximum(section/section.max(),1e-10))
        profile = fig.add_axes([.382,.343,.249,.184])
        profile.pcolormesh(base['y'],base['x'],db,shading='nearest',cmap='magma',
                           vmin=-35,vmax=0,rasterized=True)
    profile.set(xlim=(0,250),ylim=(-20,140),xticks=[0,100,200],yticks=[0,100])
    profile.set_xlabel('纵深 $y$（cm）',size=6.9,labelpad=.20)
    profile.set_ylabel('横向 $x$',size=6.9,labelpad=.25)
    profile.tick_params(length=1.9,pad=1,labelsize=6.5)
    for spine in profile.spines.values(): spine.set_visible(False)

    # Actual holdout amplitudes above the -12 dB isosurface, plotted in physical units.
    with np.load(root/'A题实跑/问题三/结果/metal_primary.npz') as metal:
        volume = metal['holdout_soft']
        db = 20*np.log10(np.maximum(volume/volume.max(),1e-10))
        ix,iy,iz = np.where(db>=-12)
        strength = (db[ix,iy,iz]+12)/12
        colormap = colors.LinearSegmentedColormap.from_list('roadmap-cloud',
                    ['#a5afc0','#816887','#b35444','#f2a84d'])
        rgba = colormap(strength); rgba[:,3] = .44+.56*strength
        cloud = fig.add_axes([.681,.260,.309,.275], projection='3d',proj_type='ortho')
        cloud.scatter(metal['x'][ix],metal['y'][iy],metal['z'][iz],c=rgba,
                      s=3.6,linewidths=0,depthshade=False,rasterized=True)
    cloud.set(xlim=(0,130),ylim=(0,250),zlim=(20,80),xticks=[0,100],
              yticks=[0,200],zticks=[20,80])
    cloud.set_box_aspect((130,250,60),zoom=1.05)
    cloud.view_init(elev=24,azim=-37)
    for axis, name in zip((cloud.xaxis,cloud.yaxis,cloud.zaxis),'xyz'):
        axis.pane.fill=False; axis.pane.set_edgecolor((.8,.84,.85,.50))
        axis.line.set_color('#a5b2b3')
        axis.set_tick_params(labelsize=5.9,pad=-4.2)
        axis.set_label_text(name,fontsize=7); axis.labelpad=-8.1
        axis._axinfo['grid'].update(color=(.75,.80,.81,.45),linewidth=.4)
    fig.savefig(out/'overview.pdf',facecolor='white',dpi=300)
    plt.close(fig)

def reference_shift():
    records=table('A题开放探索/标称距离/校准与评分组合.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.62),layout='constrained')
    for j,(ax,split,lab) in enumerate(zip(axes,['odd_to_even','even_to_odd'],['奇数组校准，偶数组测距','偶数组校准，奇数组测距'])):
        grid=np.zeros((3,3))
        for r in records:
            if r['scope']=='all' and r['split']==split:
                grid[round(float(r['train_shift_cm'])*2)+1,round(float(r['score_shift_cm'])*2)+1]=float(r['gain_cm'])
        ax.imshow(grid,cmap='BrBG',norm=colors.TwoSlopeNorm(vmin=-.12,vcenter=0,vmax=.12),aspect='auto',interpolation='nearest')
        for iy,ix in np.ndindex(grid.shape):
            ax.text(ix,iy,f'{grid[iy,ix]:+.3f}',ha='center',va='center',size=10,
                    color=('white' if abs(grid[iy,ix])>.081 else ink),weight='bold' if ix==iy else 'normal')
            if ix==iy:ax.add_patch(plt.Rectangle((ix-.47,iy-.47),.94,.94,fill=False,linewidth=1.1,color=ink))
        ax.set(xticks=[0,1,2],xticklabels=['−5','0','+5'],yticks=[0,1,2],yticklabels=['−5','0','+5'],xlabel='评分距离偏移（mm）',title=lab)
        if not j:ax.set_ylabel('校准距离偏移（mm）')
        ax.tick_params(length=0);ax.spines[:].set_visible(False)
    fig.savefig(out/'zero_shift.pdf');plt.close(fig)

def external():
    data=np.load(root/'A题实跑/独立实测对标/结果/FTD_N18_maps.npz')
    fig,axs=plt.subplots(1,3,figsize=(7,2.65),layout='constrained')
    for ax,key,title in zip(axs,['truth','soft','network'],['试件材料参照','相干聚焦','学习式介电反演']):
        mat=data[key]
        x=data['x']*1000;y=data['y']*1000
        if key=='soft':
            mat=20*np.log10(np.maximum(abs(mat)/abs(mat).max(),1e-6));vmin,vmax=-25,0;label='相对幅度（dB）';cm='magma'
        else:vmin,vmax=1,3.1;label='相对介电常数';cm='cividis'
        im=ax.pcolormesh(x,y,mat,cmap=cm,vmin=vmin,vmax=vmax,rasterized=True,shading='auto')
        ax.set_aspect('equal');ax.set(title=title,xlabel='x（mm）');ax.tick_params(labelsize=7)
        if key=='truth':ax.set_ylabel('y（mm）')
        cb=fig.colorbar(im,ax=ax,location='bottom',shrink=.90,aspect=26,pad=.04);cb.ax.tick_params(labelsize=7);cb.set_label(label,fontsize=8)
    fig.savefig(out/'fresnel.pdf');plt.close(fig)
if __name__=='__main__':
    roadmap();reference_shift();external()
