"""Check extrapolation with architectural lines which were not used to fit the nominal camera."""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, brentq
from scipy.spatial.transform import Rotation
from photo import HERE, world, measured, principal, fit, intrinsics, project, camera, unproject_z, uv_ref, D, write

# The outer grooves are used only in the additional model. The nominal model sees none.
grooves = [[(194,150),(208,200),(358,720)], [(223,150),(237,200),(382,720)],
           [(245,150),(258,200),(399,720)], [(263,150),(276,200),(415,720)]]
brick = [tuple(D["side_tall_brick_vertical_edge_floor_top"][1]),tuple(D["side_tall_brick_vertical_edge_floor_top"][0])]


def transform(uv, f, c, k, inverse=False):
    a = (np.asarray(uv,float) - c)/f
    if not inverse:
        return c + f*a*(1+k*np.sum(a*a,axis=-1,keepdims=True))
    u = a.copy()
    for _ in range(15):
        u = a/(1+k*np.sum(u*u,axis=-1,keepdims=True))
    return c+f*u


def params_to_camera(p):
    c=p[7:9]
    return camera(p[:7],c,1),np.exp(p[6]),c,p[9]


def normal_form(p,groove):
    P,f,c,k=params_to_camera(p)
    # Through the undistorted pixel of the lowest notch and the z vanishing point.
    bottom = transform(groove[-1],f,c,k,inverse=True)
    line = np.cross(np.r_[bottom,1.0],P[:,2])
    return line/np.linalg.norm(line[:2])


def residual(p,groove):
    _,f,c,k=params_to_camera(p)
    pts=transform(groove[:-1],f,c,k,inverse=True)
    return np.c_[pts,np.ones(len(pts))]@normal_form(p,groove)


def dx_error(p,groove):
    _,f,c,k=params_to_camera(p)
    u,v=groove[0]
    line=normal_form(p,groove)
    def cross(u0):
        q=transform([u0,v],f,c,k,inverse=True)
        return np.r_[q,1]@line
    return brentq(cross,u-140,u+140) - u


def main(out):
    P,f=fit(world,measured)
    K=intrinsics(f,principal)
    rt=np.linalg.solve(K,P)
    p0=np.r_[Rotation.from_matrix(rt[:,:3]).as_rotvec(),rt[:,3],np.log(f),principal,0.]
    def err(p):
        m,fc,center,rad=params_to_camera(p)
        pred=transform(project(m,world),fc,center,rad)
        return np.r_[(pred-measured).ravel(),residual(p,grooves[0]),residual(p,grooves[3])]
    low=np.r_[[-np.inf]*6,np.log(200),principal-[255.6,191.1],-.30]
    high=np.r_[[np.inf]*6,np.log(6000),principal+[255.6,191.1],.30]
    models=[("grid_pinhole",p0)]
    sol=least_squares(err,p0,bounds=(low,high),max_nfev=500)
    models.append(("grid_and_outer_grooves",sol.x))
    summary=[]; line_table=[]
    for name,p in models:
        m,fc,center,rad=params_to_camera(p)
        corners_uv=transform(project(m,world),fc,center,rad)
        grid=np.linalg.norm(corners_uv-measured,axis=1)
        # Refit corner half-height under this camera, accounting for distortion.
        upper=transform(D["side_extra_top_corner_first_row_first_col"],fc,center,rad,inverse=True)
        q=m@np.r_[world[0],1]
        a=upper*m[2,2]-m[:2,2]
        h=(q[:2]-upper*q[2])@a/(a@a)/2
        floor_uv=transform(uv_ref,fc,center,rad,inverse=True)
        xs=unproject_z(m,floor_uv,h)
        delta=xs[1]-xs[0]
        summary.append(dict(model=name,grid_rms_px=np.sqrt(np.mean(grid**2)),cx_px=center[0],cy_px=center[1],
                            focal_px=fc,radial_k1=rad,lower_corner_to_center_cm=h,
                            dx_cm=delta[0],dy_cm=delta[1],ground_distance_cm=np.linalg.norm(delta)))
        for i, g in enumerate(grooves+[brick]):
            line_table.append(dict(model=name,object="post_groove_"+str(i+1) if i<4 else "brick_edge",
                                  used_in_extra_fit=int(i in (0,3)),v_bottom=g[-1][1],v_top=g[0][1],
                                  predicted_minus_measured_top_u_px=dx_error(p,g)))
    write(out/"阵面外几何模型.csv",summary)
    write(out/"阵面外竖线残差.csv",line_table)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=HERE)
    main(ap.parse_args().out)
