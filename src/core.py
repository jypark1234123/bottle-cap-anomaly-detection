"""Shared E3/E4 detector, score and verdict. No dataset or label input to inference."""
from pathlib import Path
import hashlib, json, math, time, re, platform, sys, subprocess
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont
import numpy as np

MODEL='google/owlv2-base-patch16-ensemble'
QUERIES=['a bottle','a bottle cap']
THRESHOLD=.01; NMS_IOU=.5
LIMIT={'E3':.125,'E4':.035}
SEEDS=(42,43,44,45,46)
EXT={'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}
CFG=dict(model=MODEL,queries=QUERIES,detection_threshold=THRESHOLD,nms_iou=NMS_IOU,threshold_E3=LIMIT['E3'],threshold_E4=LIMIT['E4'],input='original RGB; no manual resize or crop',batch=1,amp=False)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def save_json(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def run_dir(root,tag):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    timestamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    for i in range(1,1000):
        p=root/f'{timestamp}_{i:03d}_{tag}'
        try:p.mkdir();return p
        except FileExistsError:continue
    raise RuntimeError('Cannot create new run directory')
def safe_product(product):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',product):raise ValueError('Product ID: letters, digits, underscore or hyphen only')
    return product
def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    inter=x*y
    return inter/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
def nms(boxes):
    keep=[]
    for score,b in sorted(boxes,reverse=True):
        if all(iou(b,c)<NMS_IOU for _,c in keep):keep.append((score,b))
    return keep
def parse_boxes(s):
    a=json.loads(s) if isinstance(s,str) else s
    assert isinstance(a,list)
    for x in a:
        assert len(x)==2 and len(x[1])==4
        assert math.isfinite(float(x[0])) and all(math.isfinite(float(t)) for t in x[1])
        assert 0<=float(x[0])<=1 and x[1][2]>x[1][0] and x[1][3]>x[1][1]
    return sorted(a,key=lambda x:(x[0],x[1]),reverse=True)
def second(boxes):
    a=parse_boxes(boxes)
    return float(a[1][0]) if len(a)>=2 else 0.
def mean_score(values):
    a=np.asarray(values,dtype=float)
    if not a.size:return None
    if not np.isfinite(a).all():raise ValueError('Nonfinite reference score')
    return float(a.mean())
def decide(raw,count,mode,mu=None,k=0,research=False,error=None):
    if mode not in LIMIT:raise ValueError('Unknown mode')
    result=dict(mode=mode,s2=raw if error is None else None,K=k if mode=='E4' else None,mu=mu if mode=='E4' else None,
                anomaly_score=None,threshold=LIMIT[mode],prediction='unavailable',reason='')
    if error:result['reason']=error;return result
    if raw is None or not math.isfinite(raw):result['reason']='invalid_score';return result
    if count<2 and not research:result['reason']='fewer_than_two_cap_candidates_retake';return result
    if mode=='E4' and (mu is None or not 1<=k<=4):result['reason']='no_valid_normal_reference';return result
    score=float(raw) if mode=='E3' else float(raw)-float(mu)
    result.update(anomaly_score=score,prediction='anomaly' if score>=LIMIT[mode] else 'good',
                  reason='research_zero_candidate_rule' if count<2 else 'fixed_threshold')
    return result
def draw(im,boxes,path):
    out=im.copy();d=ImageDraw.Draw(out);width=max(3,im.width//150)
    size=max(16,im.width//75)
    try:font=ImageFont.truetype('arial.ttf',size)
    except OSError:font=ImageFont.load_default(size=size)
    for i,(s,b) in enumerate(parse_boxes(boxes)[:2]):
        c=['#00D084','#FFAA00'][i]
        # Coordinates are original-image pixels. Drawing does not alter detector input.
        d.rectangle(b,outline=c,width=width)
        xy=(b[0],max(0,b[1]-size*1.5));label=f'{i+1}: {s:.6f}'
        d.rectangle(d.textbbox(xy,label,font=font),fill='black');d.text(xy,label,fill=c,font=font)
    out.save(path)

def cache_info():
    from huggingface_hub.constants import HF_HUB_CACHE
    p=Path(HF_HUB_CACHE)/('models--'+MODEL.replace('/','--'))/'snapshots'
    return p,sorted(x.name for x in p.iterdir() if x.is_dir()) if p.is_dir() else []
class Detector:
    def __init__(self,revision,device='cuda',download=False):
        import torch,transformers
        from transformers import Owlv2Processor,Owlv2ForObjectDetection
        from huggingface_hub import snapshot_download
        if not revision or not re.fullmatch('[0-9a-f]{40}',revision):raise ValueError('Pass the actual 40-character model snapshot revision')
        if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        self.torch=torch;self.device=device;self.revision=revision
        start=time.perf_counter()
        snap=Path(snapshot_download(repo_id=MODEL,revision=revision,local_files_only=not download))
        if snap.name!=revision:raise RuntimeError('Snapshot revision differs')
        self.proc=Owlv2Processor.from_pretrained(MODEL,revision=revision,local_files_only=True)
        self.mdl=Owlv2ForObjectDetection.from_pretrained(MODEL,revision=revision,local_files_only=True).to(device).eval()
        self.sync();load_seconds=time.perf_counter()-start;hash_start=time.perf_counter()
        files={f.relative_to(snap).as_posix():sha(f) for f in sorted(snap.rglob('*')) if f.is_file()}
        self.identity=dict(**CFG,revision=revision,snapshot_files_sha256=files,dtype=str(next(self.mdl.parameters()).dtype))
        self.environment=dict(python=platform.python_version(),torch=str(torch.__version__),transformers=transformers.__version__,cuda=torch.version.cuda,
            device=device,gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,platform=platform.platform(),
            dtype=self.identity['dtype'],amp=False,model_load_seconds=load_seconds,snapshot_hash_seconds=time.perf_counter()-hash_start,
            packages=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines(),snapshot_path=str(snap))
    def sync(self):
        if self.device=='cuda':self.torch.cuda.synchronize()
    def detect(self,im):
        # Same input, postprocess, clipping, per-query NMS and tie ordering as stage3.
        w,h=im.size;torch=self.torch
        inputs=self.proc(text=[QUERIES],images=im,return_tensors='pt').to(self.device)
        self.sync();start=time.perf_counter()
        with torch.inference_mode():outputs=self.mdl(**inputs)
        self.sync();model_ms=(time.perf_counter()-start)*1000
        post=getattr(self.proc,'post_process_grounded_object_detection',None)
        if post is None:post=self.proc.post_process_object_detection
        result=post(outputs,threshold=THRESHOLD,target_sizes=torch.tensor([[h,w]],device=self.device))[0]
        bc=[];cc=[]
        for score,label,box in zip(result['scores'].tolist(),result['labels'].tolist(),result['boxes'].tolist()):
            if label not in (0,1):raise RuntimeError(f'Unexpected query label: {label}')
            b=[max(0,min(w,box[0])),max(0,min(h,box[1])),max(0,min(w,box[2])),max(0,min(h,box[3]))]
            if b[2]<=b[0] or b[3]<=b[1]:continue
            (bc if label==0 else cc).append((score,b))
        return nms(bc),nms(cc),model_ms

def infer_path(detector,path):
    detector.sync();start=time.perf_counter()
    try:
        with Image.open(path) as f:im=f.convert('RGB')
    except (OSError,ValueError) as e:
        return None,dict(width=None,height=None,bottle_boxes_001=[],cap_boxes_001=[],bottle_count_001=None,cap_count_001=None,s2=None,
                         status='read_error',error=f'{type(e).__name__}: {e}',model_ms=None,elapsed_ms=(time.perf_counter()-start)*1000)
    bottles,caps,model_ms=detector.detect(im)
    result=dict(width=im.width,height=im.height,bottle_boxes_001=bottles,cap_boxes_001=caps,bottle_count_001=len(bottles),cap_count_001=len(caps),
                s2=second(caps),status='ok' if len(caps)>=2 else 'candidate_shortage',error='',model_ms=model_ms)
    detector.sync();result['elapsed_ms']=(time.perf_counter()-start)*1000
    return im,result

def register_scores(records):
    accepted=[r for r in records if r['status']=='ok']
    if not 1<=len(records)<=4:raise ValueError('Select 1–4 normal photos')
    return accepted,mean_score([r['s2'] for r in accepted])

def result_fields(raw):
    return {**{k:raw[k] for k in ('width','height','bottle_count_001','cap_count_001','status','error','model_ms','elapsed_ms')},
            'top2_cap_boxes':json.dumps(raw['cap_boxes_001'][:2]),'s2':raw['s2']}
