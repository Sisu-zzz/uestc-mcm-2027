"""Draw the actual image landmarks and the independent off-grid line tests."""
import argparse, csv, json, subprocess, tempfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent


def draw(out):
    chosen=json.loads((HERE/"照片选点.json").read_text())
    pdf,=(HERE.parents[1]/"竞赛题目").glob("A*/*.pdf")
    with tempfile.TemporaryDirectory() as cache:
        prefix=str(Path(cache)/"view")
        subprocess.run(["pdfimages","-f","9","-l","9","-j",str(pdf),prefix],check=True)
        im=np.asarray(Image.open(prefix+"-000.ppm")).copy()
    with (out/"阵面外竖线残差.csv").open(encoding="utf-8-sig") as f:
        table=list(csv.DictReader(f))
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.25),layout="constrained",
                             gridspec_kw={"width_ratios":[1.45,1]})
    ax.imshow(im)
    xy=np.array(chosen["side_corners_row_col_uv"])[:,2:]
    ax.scatter(*xy.T,s=18,facecolors="none",edgecolors="#23f5ee",linewidths=1.15,label="Array corners")
    xy=np.array(chosen["side_upright_base_centroid_and_shovel_footprint_reference"])
    ax.plot(*xy.T,linestyle="--",color="white",linewidth=1)
    ax.scatter(*xy.T,s=26,marker="D",color="#fbc153",edgecolors="black",linewidths=.55,label="Ground references")
    ax.legend(loc="lower left",framealpha=.94,fontsize=9)
    ax.set_title("(a) Reference points in Fig. 7(a)", loc="left")
    ax.axis("off")
    keys=["post_groove_2","post_groove_3","brick_edge"]
    for i,(model,label,color) in enumerate([("grid_pinhole","Array only","#647484"),("grid_and_outer_grooves","Array + outer grooves","#197779")]):
        values=[abs(float(next(r for r in table if r["model"]==model and r["object"]==key)["predicted_minus_measured_top_u_px"])) for key in keys]
        loc=np.arange(3)+(i-.5)*.32
        bx.bar(loc,values,width=.30,label=label,color=color)
        for x,v in zip(loc,values):
            bx.text(x,v+.5,f"{v:.1f}",ha="center",fontsize=9)
    bx.set(xticks=range(3),xticklabels=["Post groove 2","Post groove 3","Brick edge"],ylabel="Upper-end horizontal error (pixels)",ylim=(0,43))
    bx.set_title("(b) Off-array lines excluded from fitting",loc="left")
    bx.legend(loc="upper right",frameon=False,fontsize=9)
    bx.spines["top"].set_visible(False);bx.spines["right"].set_visible(False)
    fig.savefig(out/"照片参照与阵面外误差.png",dpi=190)
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=HERE)
    draw(ap.parse_args().out)
