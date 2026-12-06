"""Frozen Stage2 M2F teacher plus its existing normalized DINO token maps."""
import torch
from train_seg import build_teacher as _build_teacher


def build_teacher(source,checkpoint,device):
    model=_build_teacher(source,checkpoint,device)
    model.float().requires_grad_(False).eval()
    assert tuple(model.return_layers)==(2,5,8,11)
    return model


@torch.no_grad()
def teacher_forward(model,images):
    assert not model.training, 'The frozen Stage2 teacher must remain in eval mode'
    with torch.autocast(device_type=images.device.type,enabled=False):
        # Exactly the original teacher path, with one backbone call. Tokens are
        # already LayerNormed dense maps without CLS/register tokens.
        tokens=model.backbone.forward_tokens(images.float(),return_layers=model.return_layers)
        features=model.adapter(images.float(),tokens)
        logits=model.decoder(features)
    return {'features':features,'logits':logits,'dino_features':tokens}
