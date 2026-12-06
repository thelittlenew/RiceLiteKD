"""Original RiceLiteKD and SegFormer-B0, exposed to the archived fine-tuning loop."""
from pathlib import Path
from contextlib import nullcontext
import sys
import torch
from torch import nn
from torch.nn import functional as F

WORK=Path('/root/autodl-tmp/work')
sys.path.insert(0,str(WORK/'baseline_src/mmsegmentation'))

class NativeModel(nn.Module):
    def __init__(self,built,cpu_offload=False):
        super().__init__()
        assert not getattr(built,'with_neck',False) and not getattr(built,'with_auxiliary_head',False)
        self.backbone=built.backbone;self.decoder=built.decode_head
        self.cpu_offload=cpu_offload;self.pid=False;self.auxiliary_head=None
    def forward(self,x):
        context=torch.autograd.graph.save_on_cpu(pin_memory=True) if self.training and self.cpu_offload else nullcontext()
        with context:
            logits=self.decoder(self.backbone(x))
            return F.interpolate(logits,size=x.shape[-2:],mode='bilinear',align_corners=self.decoder.align_corners)

def build_model(config_path,cpu_offload=False):
    from mmseg.utils import register_all_modules
    from mmseg.registry import MODELS
    from mmengine.config import Config
    register_all_modules()
    cfg=Config.fromfile(str(config_path),import_custom_modules=False)
    if cfg.model.decode_head.type=='CGNetRefine7Head':
        sys.path.insert(0,str(WORK/'stage3_lite_20260926'))
        import matched_cgnet_refine7_recipe
    built=MODELS.build(cfg.model);built.init_weights()
    return NativeModel(built,cpu_offload),built
