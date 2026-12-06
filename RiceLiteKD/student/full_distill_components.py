"""Unchanged Refine7 student with DFM plus intermediate raw-DINO supervision.

ScaleKD-inspired DFM adaptation: independent original-space and DC-removed
CAP paths, with the established valid-pixel cosine objective and no pixel KL.
Removing the spatial mean removes only the DCT DC coefficient, not all low
frequencies. An independent third CAP maps the same deep student feature to
normalized raw DINO block 8. This is a ReviewKD-inspired cross-layer adaptation,
not a reproduction of either complete paper. The middle group has fixed weight 1/2 and the final-block DFM group
has weight 1/2. Original/DC-removed terms within DFM remain 1:1.
The overall coefficient is frozen by the same source-only gradient calibration.
"""
import hashlib,io,json,random
from collections import OrderedDict
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from matched_cgnet_refine7_recipe import CGNetRefine7NativeSeg


class Refine7DistillStudent(CGNetRefine7NativeSeg):
    def forward(self,x):
        features=self.native.extract_feat(x)
        logits=self.native.decode_head(features)
        logits=F.interpolate(logits,size=x.shape[-2:],mode='bilinear',align_corners=False)
        # Parameter-free P2/P3/P4/P5 signals for channel-independent attention transfer.
        pyramid=[features[1],features[2],F.avg_pool2d(features[2],2),F.avg_pool2d(features[2],4)]
        return {'logits':logits,'features':pyramid}


class FullSourceDataset(Dataset):
    def __init__(self,manifest,training=False,epoch=1):
        self.rows=json.loads(Path(manifest).read_text())
        self.training,self.epoch=training,epoch
        self.handles=OrderedDict()
    def __len__(self):return len(self.rows)
    def read(self,row,kind):
        name=row['archive']
        if name not in self.handles:
            if len(self.handles)>=8:self.handles.popitem(last=False)[1].close()
            self.handles[name]=open(name,'rb')
        f=self.handles[name];self.handles.move_to_end(name)
        f.seek(row[kind+'_offset']);data=f.read(row[kind+'_bytes'])
        assert len(data)==row[kind+'_bytes']
        return data
    def __getitem__(self,i):
        row=self.rows[i]
        # cv2 decode matches the original source Stage3 RGB conversion.
        raw=np.frombuffer(self.read(row,'image'),dtype=np.uint8)
        rgb=cv2.cvtColor(cv2.imdecode(raw,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        mask=np.array(Image.open(io.BytesIO(self.read(row,'mask'))),dtype=np.uint8)
        assert rgb.shape==(512,512,3) and mask.shape==(512,512)
        if self.training:
            rng=random.Random(42+self.epoch*1000003+i)
            if rng.random()<.5:rgb,mask=rgb[:,::-1],mask[:,::-1]
            if rng.random()<.3:rgb,mask=rgb[::-1],mask[::-1]
            if rng.random()<.3:
                k=rng.randint(1,3);rgb,mask=np.rot90(rgb,k),np.rot90(mask,k)
            if rng.random()<.5:rgb=np.clip(rgb.astype(np.float32)*rng.uniform(.8,1.2)+rng.uniform(-15,15),0,255).astype(np.uint8)
            if rng.random()<.1:rgb=cv2.GaussianBlur(np.ascontiguousarray(rgb),(3,3),0)
        rgb=(rgb.astype(np.float32)/255-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        return torch.from_numpy(rgb.copy()).permute(2,0,1),torch.from_numpy(mask.astype(np.int64).copy())


def class_weights(inventory):
    counts=inventory['pixel_counts_train']
    x=np.array([counts['background'],counts['foreground']],dtype=np.float64)
    freq=x/x.sum();weights=np.clip(np.median(freq[freq>0])/freq,.2,5.)
    weights/=weights.mean()
    return torch.tensor(weights,dtype=torch.float32)


class CrossAttentionProjector(nn.Module):
    """Train-only CAP-inspired projector; no DFM or teacher proxy path.

    Follows the components of ScaleKD's AttentionProjector: convolutional
    student stem, learned position and queries, global cross-attention and FFN.
    This adaptation retains the existing valid-pixel cosine loss and uses SDPA
    rather than materializing the attention matrix. No teacher tensor enters
    this module. Positions are interpolated only for smaller synthetic tests;
    the formal source recipe always supplies 32 x 32 grids.
    """
    def __init__(self, grid_size=32, num_heads=6):
        super().__init__()
        assert grid_size == 32 and num_heads == 6
        self.grid_size, self.num_heads, self.head_dim = grid_size, num_heads, 64
        self.student_stem = nn.Sequential(nn.Conv2d(256,256,3,padding=1),
                                          nn.BatchNorm2d(256),nn.ReLU())
        self.position = nn.Parameter(torch.empty(1,256,grid_size,grid_size))
        self.query = nn.Embedding(grid_size*grid_size,384)
        self.query_projection = nn.Sequential(nn.Conv2d(384,384,1),nn.ReLU())
        self.q = nn.Linear(384,384)
        self.k = nn.Linear(256,384)
        self.v = nn.Linear(256,384)
        self.output = nn.Linear(384,384)
        self.norm = nn.LayerNorm(384)
        self.ffn = nn.Sequential(nn.Linear(384,1536),nn.GELU(),nn.Linear(1536,384))
        nn.init.trunc_normal_(self.position,std=.02)

    def forward(self,x):
        assert x.ndim == 4 and x.shape[1] == 256
        batch, _, height, width = x.shape
        with torch.autocast(device_type=x.device.type,enabled=False):
            position=self.position
            query=self.query.weight.T.reshape(1,384,self.grid_size,self.grid_size)
            if (height,width)!=(self.grid_size,self.grid_size):
                position=F.interpolate(position,size=(height,width),mode='bilinear',align_corners=False)
                query=F.interpolate(query,size=(height,width),mode='bilinear',align_corners=False)
            tokens=(self.student_stem(x.float())+position).flatten(2).transpose(1,2)
            query=self.query_projection(query).flatten(2).transpose(1,2).expand(batch,-1,-1)
            def split_heads(value):
                return value.reshape(batch,height*width,self.num_heads,self.head_dim).transpose(1,2)
            q,k,v=split_heads(self.q(query)),split_heads(self.k(tokens)),split_heads(self.v(tokens))
            mixed=F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=False)
            mixed=mixed.transpose(1,2).reshape(batch,height*width,384)
            normalized=self.norm(self.output(mixed))
            projected=normalized+self.ffn(normalized)
            return projected.transpose(1,2).reshape(batch,384,height,width)


class FullDistillationLoss(nn.Module):
    """Unchanged CE/Dice/no-KL recipe with three train-only CAP projectors.

    The projector is training-only. It belongs to this loss and must be included
    in the optimizer and resume checkpoint, never the student export.
    """
    def __init__(self,weights,method_config=None):
        super().__init__();self.register_buffer('weights',weights)
        config=(json.loads((Path(__file__).resolve().parent/'method_config.json').read_text())
                if method_config is None else dict(method_config))
        assert config['pixel_kl_weight']==0., 'This isolated trial removes pixel KL from the objective'
        self.dense_weight=float(config['dense_weight'])
        assert np.isfinite(self.dense_weight) and self.dense_weight>0
        assert config['teacher_feature_index']==-1, 'This trial uses the final DINO block (11)'
        assert config['student_feature_index']==2, 'This trial uses pooled student feature index 2'
        assert config['projector_type']=='triple_cap_dfm_mid8'
        assert config['cap_grid_size']==32 and config['cap_num_heads']==6
        assert config['cap_ffn_ratio']==4 and config['cap_attention_dropout']==0.
        assert config['cap_attention_precision']=='float32'
        assert config['dfm_original_weight']==.5 and config['dfm_centered_weight']==.5
        assert config['dc_removal']=='per_sample_per_channel_full_spatial_mean'
        assert config['teacher_middle_feature_index']==2
        assert config['teacher_middle_block_index']==8
        assert config['teacher_return_layers']==[2,5,8,11]
        assert config['dfm_group_weight']==1/2 and config['middle_weight']==1/2
        assert config['dfm_group_weight']+config['middle_weight']==1.
        self.projector=CrossAttentionProjector(config['cap_grid_size'],config['cap_num_heads'])
        # Construct the original path first, preserving its CAP initialization.
        # The alternative path has its own queries, positions, and weights.
        self.projector_centered=CrossAttentionProjector(config['cap_grid_size'],config['cap_num_heads'])
        # Construct third: existing original/centered CAP initializations are
        # identical to DFM when created after the same student RNG state.
        self.projector_middle=CrossAttentionProjector(config['cap_grid_size'],config['cap_num_heads'])
        self.original_weight=float(config['dfm_original_weight'])
        self.centered_weight=float(config['dfm_centered_weight'])
        self.dfm_group_weight=float(config['dfm_group_weight'])
        self.middle_weight=float(config['middle_weight'])
        self.middle_feature_index=int(config['teacher_middle_feature_index'])
        assert sum(p.numel() for p in self.parameters())==config['training_only_auxiliary_parameters']==9207552

    @staticmethod
    def original_attention_loss(student,teacher,valid):
        """Unweighted original AT for source-train-only gradient calibration."""
        terms=[]
        for sf,tf,weight in zip(student['features'],teacher['features'],[1.,1.,1.,.5]):
            sa=sf.float().square().mean(1,keepdim=True)
            ta=tf.detach().float().square().mean(1,keepdim=True)
            sa=F.interpolate(sa,size=ta.shape[-2:],mode='bilinear',align_corners=False)
            mask=F.interpolate(valid[:,None].float(),size=ta.shape[-2:],mode='nearest')
            sa=F.normalize((sa*mask).flatten(1),dim=1,eps=1e-6)
            ta=F.normalize((ta*mask).flatten(1),dim=1,eps=1e-6)
            terms.append(weight*(sa-ta).square().sum(1).mean())
        return sum(terms)/3.5

    @staticmethod
    def remove_dc(value):
        """Exactly subtract each sample/channel's full HxW mean in FP32.

        This is equivalent to zeroing the (0,0) coefficient of a 2-D DCT and
        applying the inverse transform. The mean uses the entire grid, including
        ignored-label locations: the label mask is applied only to the loss.
        Masking the mean would be a different operator from the paper's DFM.
        """
        assert value.ndim==4
        value=value.float()
        return value-value.mean(dim=(-2,-1),keepdim=True)

    @classmethod
    def masked_cosine(cls,aligned,target,valid,remove_dc=False):
        assert aligned.shape==target.shape and aligned.ndim==4
        assert valid.ndim==3 and valid.shape[0]==aligned.shape[0]
        target=target.detach().float()
        aligned=aligned.float()
        if remove_dc:
            aligned=cls.remove_dc(aligned)
            target=cls.remove_dc(target)
        s=F.normalize(aligned,p=2,dim=1,eps=1e-6)
        t=F.normalize(target,p=2,dim=1,eps=1e-6)
        cosine=(s*t).sum(1)
        mask=F.interpolate(valid[:,None].float(),size=target.shape[-2:],mode='nearest')[:,0]
        return ((1-cosine)*mask).sum()/mask.sum().clamp_min(1.)

    def dense_components(self,student,teacher,valid):
        sf=student['features'][2]
        assert len(teacher['dino_features'])==4, 'Expected normalized raw DINO blocks 2/5/8/11'
        tf=teacher['dino_features'][-1].detach()
        middle_target=teacher['dino_features'][self.middle_feature_index].detach()
        assert sf.ndim==tf.ndim==4 and sf.shape[0]==tf.shape[0]
        assert sf.shape[1]==256 and tf.shape[1]==384
        assert middle_target.shape==tf.shape, 'Middle and final teacher features must share grids/channels'
        assert sf.shape[-2:]==tf.shape[-2:], 'Expected co-located 32x32 feature grids'
        assert valid.ndim==3 and valid.shape[0]==sf.shape[0]
        # The adapter/M2F pyramid is not the dense target. Use the original
        # Stage2 backbone block-11 tokens after its existing final LayerNorm.
        with torch.autocast(device_type=sf.device.type,enabled=False):
            aligned=self.projector(sf.float())
            centered=self.projector_centered(sf.float())
            intermediate=self.projector_middle(sf.float())
            return (self.masked_cosine(aligned,tf,valid),
                    self.masked_cosine(centered,tf,valid,remove_dc=True),
                    self.masked_cosine(intermediate,middle_target,valid))

    def combine_features(self,original,centered,intermediate):
        dfm=self.original_weight*original+self.centered_weight*centered
        return self.dfm_group_weight*dfm+self.middle_weight*intermediate

    def dense_loss(self,student,teacher,valid):
        return self.combine_features(*self.dense_components(student,teacher,valid))

    def forward(self,student,teacher,target):
        logits=student['logits'].float();valid=target!=255;safe=target.masked_fill(~valid,0)
        ce=(F.cross_entropy(logits,target,weight=self.weights,ignore_index=255)
            if valid.any() else logits.sum()*0.)
        probs=logits.softmax(1)*valid[:,None]
        truth=F.one_hot(safe,2).permute(0,3,1,2).float()*valid[:,None]
        dice=1-((2*(probs*truth).sum((0,2,3))+1)/(probs.sum((0,2,3))+truth.sum((0,2,3))+1)).mean()
        tl=F.interpolate(teacher['logits'].detach().float(),size=logits.shape[-2:],mode='bilinear',align_corners=False)
        kl=F.kl_div(F.log_softmax(logits/4.,1),F.softmax(tl/4.,1),reduction='none').sum(1)*16
        kd=kl[valid].mean() if valid.any() else kl.sum()*0.
        original,centered,intermediate=self.dense_components(student,teacher,valid)
        feature=self.combine_features(original,centered,intermediate)
        return {'total':ce+2*dice+self.dense_weight*feature,
                'ce':ce,'dice':dice,'kd':kd,'feature':feature,
                'feature_original':original,'feature_centered':centered,
                'feature_middle':intermediate}


def compute_training_losses(student,criterion,x,target,y,global_step):
    """Common source-trainer/preflight API; all paths share one CNN view."""
    return criterion(student(x),target,y)
