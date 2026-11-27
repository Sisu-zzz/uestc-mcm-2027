"""Run after full-volume peaks are sealed; all windows and assignments use established rules."""
import csv
import hashlib
import itertools
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def write(path,rows):
    with (HERE/path).open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)


def main():
    for line in (HERE/'预测封存.sha256').read_text().splitlines():
        digest,name=line.split();assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest
    rows=list(csv.DictReader((HERE/'封存全域峰表.csv').open())); locs=[];closures=[];sep=[]
    for method,domain in itertools.product(('published_soft','magnitude_compound'),('task','wide')):
        subset=[r for r in rows if r['method']==method and r['domain']==domain and int(r['rank'])<=3]
        locations={}
        for win in dict.fromkeys(r['window'] for r in subset):
            for target,depth in [('spade',79),('column',146),('late',205)]:
                matches=[r for r in subset if r['window']==win and abs(float(r['grid_y'])-depth)<=15]
                record=dict(method=method,domain=domain,window=win,target=target,rank='',x_cm='',y_cm='',z_cm='')
                if matches:
                    r=min(matches,key=lambda q:int(q['rank']));p=tuple(float(r[k]) for k in ('world_x','y','z'));locations[win,target]=p
                    record.update(rank=int(r['rank']),x_cm=p[0],y_cm=p[1],z_cm=p[2])
                locs.append(record)
            if (win,'spade') in locations and (win,'column') in locations:
                a,b=locations[win,'spade'],locations[win,'column']
                sep.append(dict(method=method,domain=domain,window=win,spade_column_horizontal_cm=math.dist(a[:2],b[:2])))
        pairs=[('left9','middle9'),('middle9','right9'),('left9','right9')]
        if domain=='task':pairs.insert(0,('train18','holdout9'))
        for a,b in pairs:
            for target in ('spade','column','late'):
                r=dict(method=method,domain=domain,left=a,right=b,target=target,horizontal_closure_cm='',closure_3d_cm='')
                if (a,target) in locations and (b,target) in locations:
                    p,q=locations[a,target],locations[b,target];r.update(horizontal_closure_cm=math.dist(p[:2],q[:2]),closure_3d_cm=math.dist(p,q))
                closures.append(r)
    write('各划分前三匹配.csv',locs);write('闭合对照.csv',closures);write('铲柱相距.csv',sep)
    for r in closures:
        if r['domain']=='task' and r['target']!='late':print(r['method'],r['left'],r['right'],r['target'],r['horizontal_closure_cm'],r['closure_3d_cm'])

if __name__=='__main__':main()
