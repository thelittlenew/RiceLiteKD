"""Dispatch to the already validated adapters, without changing model topology."""
import importlib.util,sys
import torch
from torch import nn
from common import ROOT,read,write,sha,state_dict
def module(kind):
    name='multiseed_native_'+kind
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,ROOT/'source'/f'{kind}_native.py')
        mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    return sys.modules[name]
def build_model(entry,early):
    kind=entry['kind']
    if kind=='m2f':
        model=early.DINOv3SegmentationModel(early.RawDINOv3Small16(image_size=512,patch_size=16,num_register_tokens=4),num_classes=2)
        built=model
    else:model,built=module(kind).build_model(entry['model_config'],False)
    model._experiment_kind=kind
    return model,built
def groups(model):
    if model._experiment_kind=='light':return module('light').parameter_groups(model)
    return [[(n,p) for n,p in model.named_parameters() if n.startswith('backbone.')==encoder] for encoder in [True,False]]
def build_optimizer(model,cfg):
    g=groups(model);assert all(g)
    assert len({id(p) for a in g for _,p in a})==len(list(model.parameters()))
    return torch.optim.AdamW([dict(params=[p for _,p in a],lr=lr,weight_decay=cfg.weight_decay) for a,lr in zip(g,[cfg.lr_backbone,cfg.lr_head])],betas=(.9,.999))
def set_encoder_trainable(model,trainable):
    for i,g in enumerate(groups(model)):
        for _,p in g:p.requires_grad_(trainable or i==1)
def make_dice(model,early):
    base=early.MultiClassDiceLoss(2,ignore_index=255).cuda()
    return module(model._experiment_kind).SemanticDiceWithAux(model,base) if model._experiment_kind in ['teacher','light'] else base
def audit_gradients(model):
    result={}
    for label,g in zip(['encoder','decoder_adapter_and_auxiliary'],groups(model)):
        tensors=[p.grad for _,p in g if p.grad is not None]
        assert tensors and all(torch.isfinite(v).all().item() for v in tensors),label
        nz=sum(bool(torch.count_nonzero(v).item()) for v in tensors);assert nz>0,label
        result[label]=dict(tensors=len(tensors),nonzero_tensors=nz)
    prefixes=[]
    if getattr(model,'pid',False):prefixes+=['decoder.p_head.','decoder.d_head.']
    aux=getattr(model,'auxiliary_head',None)
    if aux is not None:prefixes+=['auxiliary_head.'+str(i)+'.' for i in range(len(aux))] if isinstance(aux,nn.ModuleList) else ['auxiliary_head.']
    for prefix in prefixes:
        tensors=[p.grad for n,p in model.named_parameters() if n.startswith(prefix) and p.grad is not None]
        assert tensors and all(torch.isfinite(v).all().item() for v in tensors) and any(torch.count_nonzero(v).item() for v in tensors),prefix
        result[prefix]=dict(tensors=len(tensors))
    return result

def _initialize_legacy(entry,early):
    meta=ROOT/'initializations'/f"{entry['key']}.json"
    if meta.exists():
        m=read(meta);assert sha(m['path'])==m['sha256'];return m
    early.set_seed(entry['seed']);model,built=build_model(entry,early)
    assert sum(p.numel() for p in model.parameters())==entry['parameters']
    if entry['fixed_weights']:
        path=ROOT/entry['fixed_weights'];assert sha(path)==entry['fixed_weights_sha256']
        model.load_state_dict(state_dict(torch.load(path,map_location='cpu',weights_only=False)),strict=True)
    else:
        from mmengine.config import Config
        cfg=Config.fromfile(entry['model_config'],import_custom_modules=False)
        if cfg.get('load_from'):
            original=torch.load(cfg.load_from,map_location='cpu',weights_only=False);raw=state_dict(original)
            status=built.load_state_dict(raw,strict=False)
            assert not status.unexpected_keys and all(k.startswith(('decode_head.','auxiliary_head.')) for k in status.missing_keys)
            assert all(torch.equal(v,built.state_dict()[k]) for k,v in raw.items())
        path=ROOT/'initializations'/f"{entry['key']}.pth";assert not path.exists()
        torch.save(dict(state_dict=model.state_dict(),seed=entry['seed']),path)
    g=groups(model);assert all(g)
    m=dict(state='verified',model=entry['model'],seed=entry['seed'],path=str(path),sha256=sha(path),parameters=entry['parameters'],groups={label:dict(parameters=sum(p.numel() for _,p in a),names=[n for n,_ in a]) for label,a in zip(['encoder','decoder_adapter_and_auxiliary'],g)},rule='Fixed full source model for M2F/RiceLiteKD; original pretrained backbone plus seed-specific fresh head, or seed-specific random initialization for scratch models')
    write(meta,m);return m

# Only initialization is extended below. All numerical model/training helpers
# above are unchanged from the verified multiseed implementation.
from contextlib import ExitStack
from unittest.mock import patch
import hashlib
import json

RANDOM_PARAMETER_COUNTS = {'m2f': 26377161, 'rice': 705524}

def _require(condition, message):
    if not condition:
        raise RuntimeError(message)

def state_schema(state):
    return [{'name': k, 'shape': list(v.shape), 'dtype': str(v.dtype)}
            for k, v in sorted(state.items())]

def schema_sha256(state):
    return hashlib.sha256(json.dumps(state_schema(state), sort_keys=True,
                         separators=(',', ':')).encode()).hexdigest()

def tensor_sha256(state):
    digest = hashlib.sha256()
    for item in state_schema(state):
        value = state[item['name']].detach().cpu().contiguous()
        digest.update(json.dumps(item, sort_keys=True, separators=(',', ':')).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()

def component_fingerprints(model):
    prefixes = ['backbone.', 'adapter.', 'decoder.'] if model._experiment_kind == 'm2f' else ['backbone.', 'decoder.']
    state = model.state_dict()
    result = {}
    for prefix in prefixes:
        selected = {k: v for k, v in state.items() if k.startswith(prefix)}
        _require(bool(selected), 'Missing model component: ' + prefix)
        result[prefix.rstrip('.')] = dict(tensors=len(selected), tensor_sha256=tensor_sha256(selected))
    return result

def _reject_pretrained_config(value, where='model'):
    if isinstance(value, dict):
        for key, child in value.items():
            location = where + '.' + str(key)
            if key in ('pretrained', 'checkpoint'):
                _require(child is None or child is False, 'Random model has a weight source: ' + location)
            if key == 'type' and isinstance(child, str):
                _require(child.lower() != 'pretrained', 'Pretrained initializer refused: ' + location)
            _reject_pretrained_config(child, location)
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _reject_pretrained_config(child, where + '[' + str(index) + ']')

def validate_random_entry(entry):
    _require(entry.get('initialization') == 'random_all', 'Explicit random_all mode required')
    _require(entry['kind'] in RANDOM_PARAMETER_COUNTS, 'Unsupported random architecture')
    expected_parameters = 449524 if entry['kind'] == 'rice' else RANDOM_PARAMETER_COUNTS[entry['kind']]
    _require(entry['parameters'] == expected_parameters, 'Random parameter count differs')
    _require(entry.get('fixed_weights') is None and entry.get('fixed_weights_sha256') is None,
             'Random initialization must not specify fixed weights')
    for key in ['pretrained_pth', 'official_backbone_pth', 'stage1_teacher_pth', 'stage1_student_pth',
                'source_weights', 'backbone_weights']:
        _require(entry.get(key) is None, 'Random entry contains a weight source: ' + key)
    if entry['kind'] == 'm2f':
        _require(entry.get('model_config') is None, 'M2F random uses the original explicit constructor')
        config_sha = None
    else:
        from mmengine.config import Config
        cfg = Config.fromfile(entry['model_config'], import_custom_modules=False)
        _require(cfg.get('load_from') is None and not cfg.get('resume', False),
                 'Random student config must set load_from=None and resume=False')
        _require(cfg.model.backbone.type == 'CGNet' and cfg.model.decode_head.type == 'CGNetRefine7Head' and cfg.model.decode_head.channels == entry.get('decoder_channels') == 64 and tuple(cfg.model.backbone.num_channels) == (32,64,128) and tuple(cfg.model.backbone.num_blocks) == (3,13) and entry.get('backbone_blocks') == [3,13] and cfg.model.decode_head.refine_blocks == 2,
                 'Random blueprint must use CGNet M3/N13 with original64 Refine7 head')
        _reject_pretrained_config(cfg.model)
        config_sha = sha(entry['model_config'])
    descriptor = {k: entry.get(k) for k in ['key', 'model', 'seed', 'kind', 'parameters', 'initialization', 'decoder_channels', 'backbone_blocks']}
    descriptor['model_config_sha256'] = config_sha
    descriptor['native_models_sha256'] = sha(__file__)
    descriptor['finetune_early_sha256'] = sha(ROOT / 'source' / 'finetune_early.py')
    if entry['kind'] == 'rice':
        descriptor['rice_native_sha256'] = sha(ROOT / 'source' / 'rice_native.py')
    descriptor['signature_sha256'] = hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()
    return descriptor

def _block_weight_load(*args, **kwargs):
    raise RuntimeError('Random constructor attempted to load external pretrained/checkpoint weights')

def _random_build_without_loading(entry, early):
    # Guard construction, including mmengine BaseModule.init_weights. This guard
    # ends before round-trip verification of our own newly saved initialization.
    with ExitStack() as stack:
        stack.enter_context(patch.object(torch, 'load', _block_weight_load))
        stack.enter_context(patch.object(torch.hub, 'load_state_dict_from_url', _block_weight_load))
        if entry['kind'] == 'rice':
            import mmengine.runner.checkpoint as checkpoint
            for name in ['load_checkpoint', '_load_checkpoint', '_load_checkpoint_with_prefix']:
                if hasattr(checkpoint, name):
                    stack.enter_context(patch.object(checkpoint, name, _block_weight_load))
        model, built = build_model(entry, early)
    _require(all(p.device.type == 'cpu' for p in model.parameters()), 'Initialization must stay on CPU')
    _require(sum(p.numel() for p in model.parameters()) == entry['parameters'], 'Wrong parameter count')
    _require(all(torch.isfinite(v).all().item() for v in model.state_dict().values() if v.is_floating_point()),
             'Non-finite random initialization')
    return model, built

def initialize(entry, early):
    if entry.get('initialization') != 'random_all':
        return _initialize_legacy(entry, early)
    descriptor = validate_random_entry(entry)
    meta = ROOT / 'initializations' / (entry['key'] + '.json')
    if meta.exists():
        record = read(meta)
        _require(record.get('initialization') == 'random_all' and record.get('state') == 'verified',
                 'Existing receipt is not verified random initialization')
        _require(record.get('entry_signature_sha256') == descriptor['signature_sha256'],
                 'Existing random initialization entry/source signature differs')
        _require(record['model'] == entry['model'] and record['seed'] == entry['seed'] and
                 record['parameters'] == entry['parameters'], 'Existing random receipt identity differs')
        _require(record.get('loaded_external_checkpoints') == [], 'Existing receipt loaded source weights')
        expected = ROOT / 'initializations' / (entry['key'] + '.pth')
        _require(record['path'] == str(expected) and sha(expected) == record['sha256'],
                 'Random initialization path/hash differs')
        return record
    early.set_seed(entry['seed'])
    model, built = _random_build_without_loading(entry, early)
    path = ROOT / 'initializations' / (entry['key'] + '.pth')
    path.parent.mkdir(parents=True, exist_ok=True)
    _require(not path.exists(), 'Initialization exists without verified receipt; refusing overwrite')
    state = model.state_dict()
    state_schema_sha = schema_sha256(state)
    state_tensor_sha = tensor_sha256(state)
    # No official, Stage1, Stage2, source-distilled, or target weights are read.
    torch.save(dict(state_dict=state, seed=entry['seed'], initialization='random_all',
                    loaded_external_checkpoints=[], schema_sha256=state_schema_sha,
                    tensor_sha256=state_tensor_sha), path)
    restored = state_dict(torch.load(path, map_location='cpu', weights_only=False))
    _require(schema_sha256(restored) == state_schema_sha and tensor_sha256(restored) == state_tensor_sha,
             'Saved random initialization failed exact schema/tensor round-trip')
    status = model.load_state_dict(restored, strict=True)
    _require(not status.missing_keys and not status.unexpected_keys, 'Strict initialization reload failed')
    parameter_groups = groups(model)
    _require(all(parameter_groups), 'Missing encoder/decoder parameter group')
    record = dict(state='verified', initialization='random_all', model=entry['model'], seed=entry['seed'],
                  path=str(path), sha256=sha(path), parameters=entry['parameters'],
                  schema_sha256=state_schema_sha, tensor_sha256=state_tensor_sha,
                  component_fingerprints=component_fingerprints(model),
                  loaded_external_checkpoints=[], entry_signature_sha256=descriptor['signature_sha256'],
                  source_descriptor=descriptor, strict_reload=True, initialization_device='cpu',
                  groups={label: dict(parameters=sum(p.numel() for _, p in group), names=[n for n, _ in group])
                          for label, group in zip(['encoder', 'decoder_adapter_and_auxiliary'], parameter_groups)},
                  rule='Original model constructors from scratch under the declared seed; no external weights. '
                       'Standard constant norm/bias/buffer initializers remain unchanged.')
    write(meta, record)
    return record
