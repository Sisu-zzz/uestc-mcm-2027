"""Exploratory 5 cm grid for fixed column and shovel in supplied school-contest data."""
import argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter
from a_ranging_probe import (
    WINDOW, CM_PER_SAMPLE, SLOT_TX, make_reference, load_first_packets,
    aligned_window, fit_offsets, group_id
)

def local_peaks(volume, axes):
    # Depth-edge peaks and near-field peaks are left visible.
    projected = volume.max(axis=2)
    maxima = maximum_filter(projected, size=(5, 5))
    indices = np.argwhere(projected == maxima)
    order = np.argsort(projected[indices[:, 0], indices[:, 1]])[::-1]
    kept = []
    peak_xy = []
    for x, y in indices[order]:
        if any(np.hypot(x-i,y-j)<6 for i,j in kept):continue
        kept.append((x, y))
        peak_xy.append((axes[0][x], axes[1][y]))
        z=volume[x, y].argmax()
        print('  peak x,y,z(cm) and score',axes[0][x],axes[1][y],axes[2][z],round(volume[x,y,z],2))
        if len(kept) == 8:
            break
    return peak_xy

def focus(signal, positions, offsets, axes):
    # Subtract scan-invariant envelope separately inside each position subset.
    residual = signal - np.median(signal, axis=0)
    residual = np.maximum(residual, 0)
    # Normalize receiver gains using the subset, independently of the other split.
    levels = np.percentile(residual[:,:,:,70:145], 95, axis=(0,3))
    residual /= np.maximum(levels, 1)[None,:,:,None]
    xx,yy,zz = np.meshgrid(*axes,indexing='ij')
    volume = np.zeros_like(xx, dtype=float)
    for q, tx in enumerate(positions):
        d_tx = np.sqrt((xx-tx)**2+yy**2+(zz-54.5)**2)
        for row, col in np.ndindex(8,8):
            if (row,col)==SLOT_TX:continue
            rx_x = tx - (2*col+row%2-7)*3.5
            rx_z = 75.5-7*row
            d_rx = np.sqrt((xx-rx_x)**2+yy**2+(zz-rx_z)**2)
            lag=(d_rx+d_tx)/CM_PER_SAMPLE + offsets[row,col]
            volume += np.interp(lag, WINDOW, residual[q,row,col], left=0, right=0)
    return volume/(len(positions)*63)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attachments',type=Path)
    parser.add_argument('--figure', type=Path, help='Save two horizontal maximum-intensity projections')
    args=parser.parse_args()
    root=args.attachments
    ranging=next(root.glob('附件2*'))
    metal=next(root.glob('附件3*/金属柱和金属铲'))
    empty=sorted((ranging/'空场数据').glob('data*'),key=group_id)
    training=[p for p in [*ranging.glob('金属板数据/data*'),*ranging.glob('墙体数据/data*')] if group_id(p)%2]
    ref=make_reference()
    anchor=load_first_packets(empty[0],ref)
    centers=np.abs(anchor).argmax(axis=-1)
    def aligned(group):
        return aligned_window(group,ref,anchor,centers)
    bg=np.mean([aligned(p) for p in empty],axis=0)
    envelopes={p:np.abs(aligned(p)-bg) for p in training}
    r,c=np.indices((8,8))
    baselines=np.hypot((2*c+r%2-7)*3.5,(r-3)*7)
    offsets=fit_offsets(training,envelopes,baselines)
    groups=[sorted(metal.glob(f.name[:-5]+'*.dat')) for f in sorted(metal.glob('*_0.dat'))]
    assert len(groups)==27
    signals=np.asarray([np.abs(aligned(p)-bg) for p in groups])
    positions=np.arange(27)*5
    axes=(np.arange(0,131,5),np.arange(0,251,5),np.arange(20,81,5))
    volumes=[]
    peak_groups=[]
    for subset in [slice(None,None,2),slice(1,None,2)]:
        v=focus(signals[subset],positions[subset],offsets,axes)
        print('subset positions', positions[subset])
        peak_groups.append(local_peaks(v, axes)[:3])
        volumes.append(v)
    print('full-volume correlation',np.corrcoef(volumes[0].ravel(),volumes[1].ravel())[0,1])
    if args.figure:
        import matplotlib.pyplot as plt
        from matplotlib import font_manager

        mac_font = Path('/System/Library/Fonts/Hiragino Sans GB.ttc')
        if mac_font.is_file():
            font_manager.fontManager.addfont(str(mac_font))
            plt.rcParams['font.family'] = font_manager.FontProperties(fname=mac_font).get_name()
        else:
            plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Microsoft YaHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        fig, panels = plt.subplots(1, 2, figsize=(8.8, 7), sharex=True, sharey=True)
        fig.subplots_adjust(left=.10, right=.83, top=.82, bottom=.19, wspace=.13)
        limit = max(v.max() for v in volumes)
        titles = ['奇数测点（14 组）', '偶数测点（13 组）']
        for ax, v, caption, peaks in zip(panels, volumes, titles, peak_groups):
            im = ax.pcolormesh(axes[0], axes[1], v.max(axis=2).T, shading='nearest',
                               cmap='magma', vmin=0, vmax=limit)
            ax.set(title=caption, xlabel='沿扫描方向 x（cm）', xlim=(0,130), ylim=(0,250), aspect='equal')
            ax.set_xticks([0,30,60,90,120])
            ax.set_yticks([0,50,100,150,200,250])
            for letter,(x,y) in zip('ABC',peaks):
                ax.plot(x, y, marker='o', linewidth=0, mec='white', mfc='none', ms=11, mew=1.25)
                ax.annotate(letter, (x,y), xytext=(9,6), textcoords='offset points',
                            color='white', fontsize=11, fontweight='bold',
                            bbox=dict(facecolor='#282126', edgecolor='none', pad=1.3, alpha=.85))
        panels[0].set_ylabel('距阵列的纵深 y（cm）')
        fig.text(.10, .945, '金属场景有哪些反射峰可以重复看见？', weight='bold', fontsize=18)
        fig.text(.10, .89, '俯视投影 · 每个平面位置取 20–80 cm 高度内的最大强度 · 两图使用同一色标', fontsize=11)
        cax = fig.add_axes([.86,.30,.018,.39])
        colorbar=fig.colorbar(im,cax=cax)
        colorbar.set_label('归一化反射幅度')
        fig.text(.10,.075,'A、B、C 是两组都出现的反射峰。颜色越亮，回波越强。',fontsize=11)
        fig.text(.10,.035,'A、B 的相对位置与题面照片中的近铲、远柱相符。C 也能重复出现，来源待辨。',fontsize=10)
        fig.savefig(args.figure, dpi=170, facecolor='white')
        plt.close(fig)

if __name__=='__main__': main()
