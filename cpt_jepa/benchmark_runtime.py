"""Shared transforms and frozen benchmark manifests for all competing methods."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

_IO=ThreadPoolExecutor(max_workers=8,thread_name_prefix='benchmark-image-io')


class ManifestDataset(Dataset):
    def __init__(self,records,class_names,raw=False):
        self.records=records;self.classes=class_names;self.targets=[r['label'] for r in records];self.raw=raw
        self.transform=transforms.Compose([transforms.Resize(256,interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
        self.clean_pil=transforms.Compose(self.transform.transforms[:2]);self.to_tensor=transforms.Compose(self.transform.transforms[2:])

    def __len__(self):return len(self.records)

    def __getitem__(self,index):
        result=self.load_image(index)
        return (result if self.raw else self.transform(result)),self.targets[index]

    def load_image(self,index):
        with Image.open(self.records[int(index)]['path']) as image:return image.convert('RGB')

    def load_clean(self,index):return self.clean_pil(self.load_image(index))


def clean_batch(dataset,ids,device='cuda'):
    if isinstance(dataset,ManifestDataset):
        images=list(_IO.map(dataset.load_clean,ids));values=[dataset.to_tensor(image) for image in images]
    else:values=[dataset[int(i)][0] for i in ids]
    return torch.stack(values).to(device)


def _apply_augmentation(item):
    image,(i,j,h,w,flip,brightness)=item
    image=TF.resized_crop(image,i,j,h,w,[224,224],transforms.InterpolationMode.BICUBIC,antialias=True)
    if flip:image=TF.hflip(image)
    if brightness is not None:image=TF.adjust_brightness(image,brightness)
    return image


def load_benchmark(name):
    if name=='cifar100':
        from .decouple_study import ROOT
        from .foundation_runtime import cifar
        return cifar(),cifar(raw=True),json.loads((ROOT/'protocol.json').read_text())
    path=Path('results/benchmark_protocol')/name/'protocol.json';protocol=json.loads(path.read_text())
    payload=Path(protocol['manifest']).read_bytes()
    if hashlib.sha256(payload).hexdigest()!=protocol['manifest_sha256']:raise RuntimeError('Benchmark manifest changed')
    manifest=json.loads(payload)
    return ManifestDataset(manifest['records'],manifest['class_names']),ManifestDataset(manifest['records'],manifest['class_names'],raw=True),protocol


def augmented_batch(dataset,ids,rng,brightness=True,device='cuda'):
    if not isinstance(dataset,ManifestDataset):
        from .foundation_runtime import augmented_batch as cifar_batch
        return cifar_batch(dataset,ids,rng,brightness=brightness)
    values=[]
    # PIL decode/resize runs in bounded parallel windows. Draw ALL augmentation
    # randomness on the main thread, in the exact order of the serial Compose.
    # Pixel values and RNG state are verified equal, so this changes throughput
    # without changing the scientific augmentation or sampling protocol.
    for offset in range(0,len(ids),16):
        images=list(_IO.map(dataset.load_image,ids[offset:offset+16]));items=[]
        for image in images:
            i,j,h,w=transforms.RandomResizedCrop.get_params(image,(.5,1.),(3/4,4/3));flip=bool(torch.rand(1)<.5);b=None
            if brightness:_,b,_,_,_=transforms.ColorJitter.get_params((.9,1.1),None,None,None)
            items.append((image,(i,j,h,w,flip,b)))
        values.extend(dataset.to_tensor(image) for image in _IO.map(_apply_augmentation,items))
    return torch.stack(values).to(device)
