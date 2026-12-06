from pathlib import Path
import hashlib,json,os
ROOT=Path(__file__).resolve().parent
LEGACY=Path('/root/m2f_teacher_20261028')
WORK=Path('/root/autodl-tmp/work')
SEEDS=[42,7,3407]
LIGHT=['RiceLiteKD','B0','MobileNetV2','LEDNet','Fast_SCNN','MK_UNet_M','FEM_Lite']
TEACHER=['M2F','B2','ResNet50','PIDNet_M','HRNetV2_W32','UNet','CCASeg_S']
def read(p):return json.loads(Path(p).read_text())
def write(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(data,ensure_ascii=False,indent=2));os.replace(t,p)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def state_dict(raw):return raw.get('state_dict',raw.get('model',raw))
def verify_plan():
    p=read(ROOT/'plan.json')
    for path,digest in p['frozen_files'].items():assert sha(ROOT/path)==digest,path
    for path,digest in p['external_dependencies'].items():assert sha(path)==digest,path
    return p
