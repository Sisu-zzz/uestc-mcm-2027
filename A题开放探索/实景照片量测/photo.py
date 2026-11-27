"""Calibrate the side photo from its visible antenna lattice; estimate ground separations conditionally."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from scipy.linalg import rq
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
D=json.loads((HERE/"照片选点.json").read_text())
corners=np.array(D["side_corners_row_col_uv"],float)
# Apparent z is the nominal antenna center height assigned to the lower PCB corner.
world=np.column_stack((3.5*(8-corners[:,1]), np.zeros(len(corners)), 75.5-7*(corners[:,0]-1)))
measured=corners[:,2:]
uv_ref=np.array(D["side_upright_base_centroid_and_shovel_footprint_reference"])
principal=np.array(D["side_image_wh"])/2


def homography(w,uv):
    a=[]
    for (x,_,z),(u,v) in zip(w,uv):
        a.extend([[x,z,1,0,0,0,-u*x,-u*z,-u],[0,0,0,x,z,1,-v*x,-v*z,-v]])
    h=np.linalg.svd(a)[2][-1].reshape(3,3)
    return h/h[2,2]


def intrinsics(f,center,aspect=1):
    return np.array([[f*aspect,0,center[0]],[0,f,center[1]],[0,0,1]])


def camera(params, center, aspect):
    R=Rotation.from_rotvec(params[:3]).as_matrix()
    t=params[3:6]
    K=intrinsics(np.exp(params[6]),center,aspect)
    return K@np.column_stack((R,t))


def project(P,w):
    q=np.column_stack((w,np.ones(len(w))))@P.T
    return q[:,:2]/q[:,2,None]


def fit(w,uv,center=principal,aspect=1):
    h=homography(w,uv)
    K=intrinsics(1300,center,aspect)
    h2=np.linalg.solve(K,h)
    h2/=np.mean(np.linalg.norm(h2[:,:2],axis=0))
    x,z,t=h2.T
    raw=np.column_stack((x,np.cross(z,x),z))
    u,_,v=np.linalg.svd(raw)
    R=u@np.diag([1,1,np.linalg.det(u@v)])@v
    ini=np.r_[Rotation.from_matrix(R).as_rotvec(), t, np.log(1300)]
    def err(p):
        return (project(camera(p,center,aspect),w)-uv).ravel()
    sol=least_squares(err,ini, bounds=(np.r_[np.full(6,-np.inf),np.log(200)],
                                       np.r_[np.full(6,np.inf),np.log(6000)]),max_nfev=400)
    return camera(sol.x,center,aspect),np.exp(sol.x[-1])


def unproject_z(P,uv,z):
    h=P[:,[0,1,3]].copy()
    h[:,2]+=P[:,2]*z
    xy=np.linalg.solve(h,np.c_[uv,np.ones(len(uv))].T).T
    return xy[:,:2]/xy[:,2,None]


def corner_half_height(P):
    # In the nominal corner coordinates top and bottom have the same x,y.
    q=P@np.r_[world[0],1]
    u,v=D["side_extra_top_corner_first_row_first_col"]
    ray=np.array([u*P[2,2]-P[0,2],v*P[2,2]-P[1,2]])
    delta=np.array([q[0]-u*q[2],q[1]-v*q[2]])@ray/(ray@ray)
    return delta/2


def sensor(P):
    k,r=rq(P[:,:3]); d=np.diag(np.where(np.diag(k)<0,-1.,1.))
    k=k@d
    return k/k[2,2]


def base_result(P,uv=uv_ref,bias=0):
    h=corner_half_height(P)+bias
    xy=unproject_z(P,uv,h)
    dx,dy=xy[1]-xy[0]
    return h,dx,dy,np.hypot(dx,dy)


def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    P,f=fit(world,measured)
    fituv=project(P,world); xyerr=np.linalg.norm(fituv-measured,axis=1)
    points=[]
    for i in range(len(world)):
        keep=np.arange(len(world))!=i
        sub,_=fit(world[keep],measured[keep])
        cv=np.linalg.norm(project(sub,world[i:i+1])[0]-measured[i])
        points.append(dict(row=int(corners[i,0]),column=int(corners[i,1]),u=measured[i,0],v=measured[i,1],
                           predicted_u=fituv[i,0],predicted_v=fituv[i,1],resid_px=xyerr[i],leave_one_out_px=cv))
    write(out/"阵元重投影.csv",points)
    mods=[]
    for du,dv,ar,name in [(0,0,1,"nominal"),(-85,0,1,"cx_minus_5pctW"),(85,0,1,"cx_plus_5pctW"),
                         (0,-64,1,"cy_minus_5pctH"),(0,64,1,"cy_plus_5pctH"),
                         (0,0,.97,"aspect_0.97"),(0,0,1.03,"aspect_1.03")]:
        m,f0=fit(world,measured,principal+[du,dv],ar)
        for bias in (0,-2,2) if name=="nominal" else (0,):
            h,dx,dy,dist=base_result(m,bias=bias)
            mods.append(dict(model=name,ground_height_bias_cm=bias,focal_y_px=f0,
                           grid_rms_px=np.sqrt(np.mean(np.sum((project(m,world)-measured)**2,axis=1))),
                           half_board_cm=h-bias,shovel_minus_column_x_cm=dx,
                           shovel_minus_column_y_cm=dy,ground_dist_cm=dist))
    write(out/"相机与地面敏感性.csv",mods)
    h,dx,dy,dist=base_result(P)
    footprint1=unproject_z(P,np.array(D["side_upright_ground_vertices"]),h)
    footprint2=unproject_z(P,np.array(D["side_shovel_ground_vertices"]),h)
    dd=(footprint2[:,None]-footprint1).reshape(-1,2)
    rng=np.random.default_rng(117)
    samples=[]
    for _ in range(250):
        m,_=fit(world,measured+rng.normal(size=measured.shape)*1.5)
        samples.append(base_result(m,uv_ref+rng.normal(size=uv_ref.shape)*3)[1:])
    # Apply a depth rescaling to a reconstructed metric world and inverse-rescale camera columns.
    # Each camera, including a second independent view, obeys the same algebraic identity.
    ground=np.c_[unproject_z(P,uv_ref,h),[h,h]]
    all3=np.vstack([world,ground])
    scenarios=[]
    for scale in (.70,1.,1.30):
        T=np.diag([1.,scale,1.,1.])
        cam=P@np.linalg.inv(T)
        other=all3*T.diagonal()[:3]
        delta=other[-1]-other[-2]
        k=sensor(cam)
        scenarios.append(dict(y_scale=scale,max_change_in_predicted_pixel=np.abs(project(P,all3)-project(cam,other)).max(),
                              dx_cm=delta[0],dy_cm=delta[1],length_cm=np.linalg.norm(delta),fx_px=k[0,0],fy_px=k[1,1],
                              skew_px=k[0,1],cx_px=k[0,2],cy_px=k[1,2]))
    write(out/"同投影反例.csv",scenarios)
    result={"reference_pixels":uv_ref.tolist(),"grid_rms_px":float(np.sqrt(np.mean(xyerr**2))),
            "grid_max_px":float(xyerr.max()),"leave_one_out_max_px":max(r["leave_one_out_px"] for r in points),
            "grid_focal_px":f,"conditional_lower_corner_to_center_cm":h,
            "footprint_offset_dx_dy_cm":[dx,dy],"footprint_ground_distance_cm":dist,
            "visible_chosen_edges_dx_dy_range_cm":np.quantile(dd,[0,1],axis=0).tolist(),
            "point_jitter_250_q025_q50_q975_dx_dy_distance_cm":np.quantile(samples,[.025,.5,.975],axis=0).tolist(),
            "P_side":P.tolist()}
    (out/"照片量测冻结.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE)
    main(p.parse_args().out)
