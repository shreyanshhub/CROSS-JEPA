"""Pinned official ViT-H loading, CIFAR transforms, and immutable profile caches."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets,transforms

from .foundation_profiles import MaskBank,foundation_profiles
from .upstream import IJepaAdapter,_strip_distributed_prefix,sha256_file

PRISTINE=Path('artifacts/checkpoints/pristine/IN1K-vit.h.14-300e.pth.tar')
PRISTINE_HASH='0382013c481743e9ccea89f970bc6c6aa126aa19a62127500d6e672a641aae22'


def load_models(checkpoint='original',device='cuda'):
    actual=PRISTINE if checkpoint=='original' else Path(checkpoint)
    if sha256_file(PRISTINE)!=PRISTINE_HASH:raise RuntimeError('Pristine ViT-H integrity failure')
    state=torch.load(actual,map_location='cpu',weights_only=False,mmap=True)
    random_seed=state.get('initialization_seed')
    # Model construction never changes the caller's augmentation RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(random_seed or 0).get_state())
        encoder,predictor=IJepaAdapter().build('vit_huge',224,14,12,384)
    encoder.load_state_dict(_strip_distributed_prefix(state['encoder']),strict=True)
    if 'predictor' in state:
        predictor.load_state_dict(_strip_distributed_prefix(state['predictor']),strict=True)
        predictor_source=str(actual)
    elif random_seed is not None:
        # Recreate the random predictor from the same seeded constructor used by
        # foundation_probe; never give the untrained control learned weights.
        predictor_source=f'untrained constructor seed {random_seed}'
    else:
        reference=torch.load(PRISTINE,map_location='cpu',weights_only=False,mmap=True)
        predictor.load_state_dict(_strip_distributed_prefix(reference['predictor']),strict=True);del reference
        predictor_source=str(PRISTINE)
    metadata=dict(checkpoint=str(actual),checkpoint_sha256=sha256_file(actual),predictor_source=predictor_source,
                  architecture='official ViT-H/14, 224, predictor depth12 width384',initialization_seed=random_seed)
    del state
    return encoder.to(device).eval(),predictor.to(device).eval(),metadata


def cifar(raw=False,test=False):
    transform=transforms.ToTensor() if raw else transforms.Compose([
        transforms.Resize((224,224),interpolation=transforms.InterpolationMode.BICUBIC),transforms.ToTensor(),
        transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    return datasets.CIFAR100('data/raw',train=not test,download=False,transform=transform)


def augmented_batch(ds,ids,rng,brightness=True):
    images=torch.stack([ds[int(i)][0] for i in ids]).cuda()
    images=torch.where(torch.rand(len(images),1,1,1,device='cuda')>.5,images.flip(-1),images)
    if brightness:images=(images*torch.empty(len(images),1,1,1,device='cuda').uniform_(.9,1.1)).clamp(0,1)
    padded=torch.nn.functional.pad(images,(4,4,4,4),mode='reflect');offsets=rng.integers(0,9,size=(len(images),2))
    images=torch.stack([padded[i,:,int(a):int(a)+32,int(b):int(b)+32] for i,(a,b) in enumerate(offsets)])
    images=torch.nn.functional.interpolate(images,size=(224,224),mode='bicubic',align_corners=False,antialias=True).clamp(0,1)
    mean=images.new_tensor((.485,.456,.406))[None,:,None,None];std=images.new_tensor((.229,.224,.225))[None,:,None,None]
    return (images-mean)/std


@torch.no_grad()
def cached_features(encoder,predictor,ds,ids,bank,out,checkpoint_hash,families=(8,9),batch_size=16):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    geometry_config=(bank.receipt(),families)
    if hasattr(ds,'records'):geometry_config+=(repr(ds.transform),tuple(ds.classes))
    geometry=hashlib.sha256(str(geometry_config).encode()).hexdigest()
    values=[];labels=[]
    for offset in range(0,len(ids),batch_size):
        selected=ids[offset:offset+batch_size];path=out/f'{offset:05d}.npz'
        if path.exists():
            saved=np.load(path)
            if saved['ids'].tolist()!=selected or saved['checkpoint_sha256'].item()!=checkpoint_hash or saved['geometry'].item()!=geometry:
                raise RuntimeError(f'Feature-cache provenance mismatch: {path}')
            x=saved['profiles'];y=saved['labels']
        else:
            images=torch.stack([ds[int(i)][0] for i in selected]).cuda()
            with torch.autocast('cuda',dtype=torch.bfloat16):x=foundation_profiles(encoder,predictor,images,families,bank).float().cpu().numpy()
            y=np.array(ds.targets)[selected]
            np.savez_compressed(path,profiles=x,labels=y,ids=selected,checkpoint_sha256=checkpoint_hash,geometry=geometry)
        values.append(x);labels.append(y)
        if offset%512==0:print(f'cached profiles {offset+len(selected)}/{len(ids)}',flush=True)
    return np.concatenate(values),np.concatenate(labels)
