"""Complete native JEPA systems, with no unchanged learned encoder at release."""
import copy
from pathlib import Path

import torch
from torch import nn

from .foundation_profiles import profile_layers
from .foundation_runtime import PRISTINE,PRISTINE_HASH
from .upstream import IJepaAdapter,_strip_distributed_prefix,sha256_file

COMPONENTS=('encoder','predictor','target_encoder')


class WholeJEPA(nn.Module):
    def __init__(self,encoder,predictor,target_encoder):
        super().__init__();self.encoder=encoder;self.predictor=predictor;self.target_encoder=target_encoder


def load_system(checkpoint='original',device='cuda'):
    actual=PRISTINE if checkpoint=='original' else Path(checkpoint)
    if sha256_file(PRISTINE)!=PRISTINE_HASH:raise RuntimeError('Pristine JEPA integrity failure')
    state=torch.load(actual,map_location='cpu',mmap=True,weights_only=False)
    if any(k not in state for k in COMPONENTS):raise RuntimeError('Complete JEPA checkpoint requires encoder, predictor and target_encoder')
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(0).get_state());encoder,predictor=IJepaAdapter().build('vit_huge',224,14,12,384);target=copy.deepcopy(encoder)
    system=WholeJEPA(encoder,predictor,target)
    for name in COMPONENTS:getattr(system,name).load_state_dict(_strip_distributed_prefix(state[name]),strict=True)
    metadata=dict(checkpoint=str(actual),checkpoint_sha256=sha256_file(actual),source_checkpoint_sha256=PRISTINE_HASH,
        architecture='Complete official I-JEPA ViT-H/14: context encoder, depth12 width384 predictor, target encoder',components=list(COMPONENTS))
    del state;return system.to(device).eval(),metadata


def frozen_reference(system):
    reference=copy.deepcopy(system).eval()
    for p in reference.parameters():p.requires_grad=False
    # Autocast already casts these exact weights to bf16 during reference
    # forward passes. Store their cast copies; retain norms, positions and mask
    # tokens in fp32 to preserve the original mixed-precision calculation.
    for module in reference.modules():
        if isinstance(module,(nn.Linear,nn.Conv2d)):
            for p in module.parameters(recurse=False):p.data=p.data.to(torch.bfloat16)
    return reference


def prepare_inference_storage(system):
    """Store the same bf16 Linear/Conv values already used by eval autocast.

    Norms, positions and mask tokens retain their original precision. This is
    restricted to fully frozen systems and never changes training parameters.
    """
    if any(p.requires_grad for p in system.parameters()):raise RuntimeError('Inference storage requires frozen parameters')
    converted=0
    for module in system.modules():
        if isinstance(module,(nn.Linear,nn.Conv2d)):
            for p in module.parameters(recurse=False):
                if p.dtype!=torch.bfloat16:p.data=p.data.to(torch.bfloat16);converted+=p.numel()
    return dict(linear_conv_storage='bf16: identical cast values to existing bf16-autocast evaluation',
                normalization_positions='original precision',converted_parameters=converted)


def _tokens_and_depths(encoder,images):
    captured={};handles=[];layers=profile_layers(encoder)
    for layer in layers:
        def hook(_module,_input,output,key=layer):captured[key]=output.mean(1)
        handles.append(encoder.blocks[layer].register_forward_hook(hook))
    try:tokens=encoder(images)
    finally:
        for h in handles:h.remove()
    return tokens,[captured[k] for k in layers]


def system_profiles(system,images,families,bank,offset=0,depths=True,context_embedding=None):
    if depths:
        context_full,context_depths=_tokens_and_depths(system.encoder,images)
        target_full,target_depths=_tokens_and_depths(system.target_encoder,images)
    else:
        context_full=system.encoder(images) if context_embedding is None else context_embedding[:,None]
        target_full=system.target_encoder(images);context_depths=target_depths=[]
    contexts=[];predictions=[];targets=[]
    for family in families:
        context,target=bank.get(family,len(images),images.device,offset)
        tokens=system.encoder(images,context);pred=system.predictor(tokens,context,target)
        pred=pred.reshape(len(target),len(images),pred.shape[1],pred.shape[2]).mean(2).transpose(0,1)
        contexts.append(tokens.mean(1));predictions.extend(pred.unbind(1))
        if depths:
            for mask in target:targets.append(torch.gather(target_full,1,mask[:,:,None].expand(-1,-1,target_full.shape[-1])).mean(1))
    prediction_mean=torch.stack(predictions,dim=1).mean(1)
    primary=[context_full.mean(1),target_full.mean(1),prediction_mean]
    if not depths:return torch.stack(primary,dim=1)
    return torch.stack(primary+context_depths+target_depths+contexts+predictions+targets,dim=1)


def released_state(system):
    # Only edited learned components belong in the release. Frozen references
    # and pre-unlearning weights must never be embedded as auxiliary fields.
    return {name:getattr(system,name).state_dict() for name in COMPONENTS}


def component_changes(system,source_state):
    result={}
    for name in COMPONENTS:
        delta=norm=0.;changed=0
        source=_strip_distributed_prefix(source_state[name])
        for key,parameter in getattr(system,name).named_parameters():
            before=source[key].detach().cpu().double()
            after=parameter.detach().cpu().double();delta+=float((after-before).square().sum());norm+=float(before.square().sum());changed+=int((after!=before).sum())
        result[name]=dict(relative_weight_norm=(delta/norm)**.5,changed_parameters=changed)
    return result
