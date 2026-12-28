"""General-use CLI: separate registration and inspection, no research CSV access."""
import argparse,csv,json,sys,time
from pathlib import Path
from .core import *

def paths(values):
    out=[]
    for v in values:
        p=Path(v)
        if p.is_dir():out.extend(sorted(x for x in p.iterdir() if x.is_file() and x.suffix.lower() in EXT))
        else:out.append(p)
    if not out:raise ValueError('No input images')
    if len(set(p.resolve() for p in out))!=len(out):raise ValueError('Duplicate image paths')
    return out

def write_csv(path,rows):
    if not rows:raise ValueError('No rows')
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def register(det,product,images,out):
    start=time.perf_counter();records=[]
    for i,p in enumerate(images,1):
        im,r=infer_path(det,p)
        records.append(dict(filename=p.name,photo_index=i,status=r['status'],reason=r['error'] or ('fewer_than_two_cap_candidates' if r['status']!='ok' else ''),s2=r['s2'],model_ms=r['model_ms'],elapsed_ms=r['elapsed_ms']))
        if im is not None:draw(im,r['cap_boxes_001'],out/f'reference_{i:02d}.jpg')
    accepted,mu=register_scores(records)
    write_csv(out/'registration.csv',records)
    save_json(out/'registration_result.json',dict(product=product,requested=len(records),accepted=len(accepted),rejected=len(records)-len(accepted),mu=mu,registration_seconds=time.perf_counter()-start))
    if not accepted:
        print('REGISTRATION REFUSED: no valid reference; choose other normal photos.');return None
    data=dict(product=product,K=len(accepted),mu=mu,photos=accepted,identity=det.identity)
    save_json(out/'product.json',data);print('REGISTERED:',product,'K=',len(accepted),'mu=',repr(mu));return data

def inspect(det,product,images,mode,reg,out):
    if reg:
        if reg['product']!=product or reg['identity']!=det.identity:raise ValueError('Registration product/model/settings differ: register again using matching revision')
        if not 1<=reg['K']<=4 or reg['K']!=len(reg['photos']) or any(r['status']!='ok' for r in reg['photos']) or mean_score([r['s2'] for r in reg['photos']])!=reg['mu']:raise ValueError('Registration integrity invalid')
    rows=[]
    for i,p in enumerate(images,1):
        im,r=infer_path(det,p);start=time.perf_counter()
        verdict=decide(r['s2'],r['cap_count_001'] or 0,mode,reg['mu'] if reg else None,reg['K'] if reg else 0,error=r['error'] or None)
        elapsed=r['elapsed_ms']+(time.perf_counter()-start)*1000
        image_name=f'inspection_{i:04d}.jpg' if im is not None else ''
        if im is not None:draw(im,r['cap_boxes_001'],out/image_name)
        row=dict(file=p.name,product=product,**result_fields(r),**{k:v for k,v in verdict.items() if k!='s2'},box_image=image_name,inspection_ms=elapsed)
        rows.append(row);print(p.name,verdict['prediction'],verdict['reason'],verdict['anomaly_score'],flush=True)
    write_csv(out/'predictions.csv',rows)
    return rows

def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='command',required=True)
    sub.add_parser('cache')
    for cmd in ('register','inspect'):
        p=sub.add_parser(cmd);p.add_argument('--product',required=True);p.add_argument('--images',nargs='+',required=True)
        p.add_argument('--revision',required=True);p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
        p.add_argument('--download',action='store_true');p.add_argument('--runs',default='runs')
        if cmd=='inspect':
            p.add_argument('--mode',choices=list(LIMIT),required=True)
            p.add_argument('--registration',type=Path)
    a=ap.parse_args()
    if a.command=='cache':
        p,ids=cache_info();print(p);print('\n'.join(ids) or '(no snapshots)');return
    product=safe_product(a.product);ims=paths(a.images)
    if a.command=='register' and not 1<=len(ims)<=4:ap.error('Register 1–4 photos')
    if a.command=='inspect' and ((a.mode=='E4')!=bool(a.registration)):ap.error('E4 requires --registration; E3 does not use it')
    reg=load_json(a.registration) if a.command=='inspect' and a.registration else None
    out=run_dir(a.runs,a.command);print('RUN:',out.resolve(),flush=True)
    save_json(out/'command.json',sys.argv)
    det=Detector(a.revision,a.device,a.download);save_json(out/'settings.json',det.identity);save_json(out/'environment.json',det.environment)
    if a.command=='register':register(det,product,ims,out)
    else:inspect(det,product,ims,a.mode,reg,out)
    print('COMPLETE:',out.resolve())
if __name__=='__main__':main()
