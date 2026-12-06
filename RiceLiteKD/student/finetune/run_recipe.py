from pathlib import Path
import argparse,importlib.util,json,math,os,sys,time
from common import ROOT,WORK,write,sha,read,state_dict,verify_plan
os.environ.setdefault("OMP_NUM_THREADS","4")
os.environ.setdefault("MKL_NUM_THREADS","4")
def setup():
    import torch
    torch.set_num_threads(4)
    sys.path.insert(0, str(WORK/'baseline_src/mmsegmentation'))
    spec = importlib.util.spec_from_file_location('early', ROOT/'source/finetune_early.py')
    early = importlib.util.module_from_spec(spec); sys.modules['early'] = early; spec.loader.exec_module(early)
    import native_models as native
    return torch, early, native

def metrics(matrix):
    import numpy as np
    a=np.asarray(matrix,dtype=np.float64);tp=np.diag(a)
    iou=tp/np.maximum(a.sum(0)+a.sum(1)-tp,1);dice=2*tp/np.maximum(a.sum(0)+a.sum(1),1)
    return dict(miou=float(iou.mean()),panicle_iou=float(iou[1]),mean_dice=float(dice.mean()),class_iou=iou.tolist(),class_dice=dice.tolist(),confusion_matrix=np.asarray(matrix,dtype=np.int64).tolist())

def score_fp32(model,loader,run,split):
    import torch,numpy as np
    from PIL import Image
    model.eval();total=np.zeros((2,2),dtype=np.int64);records=[]
    with torch.inference_mode():
        for image,gt,names in loader:
            logits=model(image.cuda())
            if logits.shape[-2:]!=gt.shape[-2:]:logits=torch.nn.functional.interpolate(logits,size=gt.shape[-2:],mode='bilinear',align_corners=False)
            pred=logits.argmax(1).cpu().numpy();gt=gt.numpy()
            for p,g,n in zip(pred,gt,names):
                valid=g!=255;cm=np.bincount(2*g[valid]+p[valid],minlength=4).reshape(2,2)
                total+=cm;records.append(dict(image=n,**metrics(cm)))
                if split=='test':
                    target=run/'predictions';target.mkdir(exist_ok=True);Image.fromarray((p*255).astype('uint8')).save(target/(Path(n).stem+'.png'))
    write(run/(split+'_per_image.json'),records)
    return dict(images=len(records),**metrics(total))

def run_one(job_name,smoke=False):
    torch,early,native=setup()
    from torch.utils.data import DataLoader
    plan=verify_plan();job=next(j for j in plan['jobs'] if j['name']==job_name);entry=plan['entries'][job['entry']]
    initialization=native.initialize(entry,early)
    for path,digest in [(job['config'],job['config_sha256']),(job['manifest'],job['manifest_sha256']),(initialization['path'],initialization['sha256'])]:assert sha(path)==digest
    cfg=early.TrainConfig(**json.loads(Path(job['config']).read_text()))
    run=ROOT/('smoke' if smoke else 'runs')/(entry['key'] if smoke else job['name']);run.mkdir(parents=True,exist_ok=True)
    if (run/'result.json').exists():return
    cfg.output_dir=str(run);early.set_seed(cfg.seed)
    rows=json.loads(Path(job['manifest']).read_text());pairs={k:[(x['image'],x['mask']) for x in v] for k,v in rows.items()}
    sets={k:early.RiceSEGDataset('','',cfg,train=k=='train',pairs=v[:entry.get('smoke_train_samples',16) if k=='train' else 8] if smoke else v,already_validated=True) for k,v in pairs.items()}
    if sets['train'].albu_transform is not None:sets['train'].albu_transform.set_random_seed(cfg.seed)
    loaders={k:DataLoader(v,batch_size=cfg.batch_size,shuffle=k=='train',num_workers=cfg.num_workers,pin_memory=True,drop_last=False,persistent_workers=True) for k,v in sets.items()}
    model,_=native.build_model(entry,early);model.cuda()
    model.load_state_dict(state_dict(torch.load(initialization['path'],map_location='cpu',weights_only=False)),strict=True)
    assert sum(p.numel() for p in model.parameters())==entry['parameters']
    weights=early.compute_class_weights(cfg.train_mask_dir,2,255,cfg.class_weight_max,pairs=pairs['train']).cuda()
    ce=torch.nn.CrossEntropyLoss(weight=weights,ignore_index=255)
    dice=native.make_dice(model,early)
    optimizer=native.build_optimizer(model,cfg);scaler=early.GradScaler(enabled=True)
    if smoke:
        from amp_smoke_audit import ActualUpdateAudit
        assert cfg.freeze_backbone_epochs==2
        gradient_check=ActualUpdateAudit(model,optimizer,scaler,native.audit_gradients)
    history=[];best=-1.;best_epoch=None;started=time.time()
    assert not (run/'last.pth').exists(), 'Do not silently restart an interrupted run without restoring RNG and augmentation state'
    for epoch in range(1,(3 if smoke else cfg.epochs)+1):
        native.set_encoder_trainable(model,epoch>cfg.freeze_backbone_epochs)
        if epoch<=cfg.freeze_backbone_epochs:model.backbone.eval()
        lr_b=early.cosine_lr(cfg.lr_backbone,cfg.lr_backbone*cfg.min_lr_ratio,epoch,cfg.epochs,cfg.warmup_epochs)
        lr_h=early.cosine_lr(cfg.lr_head,cfg.lr_head*cfg.min_lr_ratio,epoch,cfg.epochs,cfg.warmup_epochs)
        if epoch<=cfg.freeze_backbone_epochs:lr_b=0.
        early.set_optimizer_lr(optimizer,lr_b,lr_h)
        write(run/'progress.json',dict(state='training',epoch=epoch,epochs=cfg.epochs,time=time.time(),pid=os.getpid()))
        if smoke:gradient_check.begin_epoch(epoch)
        train=early.train_one_epoch(model,loaders['train'],optimizer,ce,dice,scaler,torch.device('cuda'),cfg,epoch)
        assert all(math.isfinite(v) for v in train.values())
        if smoke:print(json.dumps(dict(smoke_epoch=epoch,amp_scale=scaler.get_scale(),train_batches=len(loaders['train']))),flush=True)
        if smoke and epoch == 3:
            write(run/'gradient_audit.json',gradient_check.report())
        val=early.evaluate(model,loaders['val'],ce,dice,torch.device('cuda'),cfg,desc=f'Val {epoch}')
        assert math.isfinite(val['miou'])
        history.append(dict(epoch=epoch,train=train,val=val,lr_encoder=lr_b,lr_adapter_decoder=lr_h,time=time.time()));write(run/'history.json',history)
        if val['miou']>best:
            best=val['miou'];best_epoch=epoch
            temporary=run/'best_model.tmp.pth';torch.save(dict(state_dict=model.state_dict(),epoch=epoch,validation_miou=best),temporary);os.replace(temporary,run/'best_model.pth')
            write(run/'selection.json',dict(epoch=epoch,validation_miou=best,precision='FP16',criterion='validation mIoU only'))
        if epoch%10==0 or epoch==(3 if smoke else cfg.epochs):
            temporary=run/'last.tmp.pth';torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),epoch=epoch,history=history,best=best,best_epoch=best_epoch),temporary);os.replace(temporary,run/'last.pth')
        print(json.dumps(dict(epoch=epoch,train_loss=train['loss'],val_miou=val['miou'],best=best,best_epoch=best_epoch)),flush=True)
    if smoke:
        write(run/'result.json',dict(state='smoke_passed',epochs=3,parameters=entry['parameters'],peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20,initialization_sha256=initialization['sha256']));return
    checkpoint=run/'best_model.pth';model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict'],strict=True)
    val=score_fp32(model,loaders['val'],run,'val');assert abs(val['miou']-best)<.001
    write(run/'selection_final.json',dict(epoch=best_epoch,validation_miou_fp16=best,validation_miou_fp32=val['miou'],checkpoint_sha256=sha(checkpoint)))
    test=score_fp32(model,loaders['test'],run,'test');assert [val['images'],test['images']]==job['counts'][1:]
    result=dict(**job,state='complete',parameters=entry['parameters'],validation=val,test=test,selection=dict(epoch=best_epoch,validation_miou=best,criterion='validation mIoU only'),checkpoint_sha256=sha(checkpoint),test_used_for_selection=False,initialization_sha256=initialization['sha256'],plan_sha256=sha(ROOT/'plan.json'),seconds=time.time()-started,time=time.time())
    write(run/'result.json',result);write(run/'progress.json',dict(state='complete',epoch=120,time=time.time()));print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["run","smoke","initialize"]);p.add_argument("--job",required=True);a=p.parse_args()
    if a.mode=="initialize":
        torch,early,native=setup();plan=verify_plan();job=next(j for j in plan["jobs"] if j["name"]==a.job);print(json.dumps(native.initialize(plan["entries"][job["entry"]],early)))
    else:run_one(a.job,a.mode=="smoke")
