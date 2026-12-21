"""Geometry-aware profiles using the pinned official I-JEPA block-mask collator."""
import math

import torch


class MaskBank:
    def __init__(self,input_size=224,patch_size=14,families=range(12),min_keep=10):
        from src.masks.multiblock import MaskCollator
        self.masks={};self.input_size=input_size;self.patch_size=patch_size
        self.num_patches=(input_size//patch_size)**2
        for family in families:
            seed=6107+family
            collator=MaskCollator(input_size=(input_size,input_size),patch_size=patch_size,
                enc_mask_scale=(.85,1.),pred_mask_scale=(.15,.2),aspect_ratio=(.75,1.5),nenc=1,npred=4,min_keep=min_keep,allow_overlap=False)
            collator._itr_counter.value=seed-1
            # The collator uses CPU global randint for locations. Seed only that
            # generator, restore it, and never reset CUDA augmentation randomness.
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
                _,contexts,targets=collator([(torch.zeros(3,input_size,input_size),0)])
            self.masks[family]=(contexts,targets)

    def get(self,family,batch,device,offset=0):
        contexts,targets=self.masks[family]
        return [m.to(device).expand(batch,-1) for m in contexts],[m.to(device).expand(batch,-1) for m in targets]

    def receipt(self):
        return dict(input_size=self.input_size,patch_size=self.patch_size,num_patches=self.num_patches,
            generator='Pinned official src.masks.multiblock.MaskCollator; one deterministic block family expanded across images',
            families={str(k):dict(context=[v[0].tolist() for v in context],target=[v[0].tolist() for v in target]) for k,(context,target) in self.masks.items()})


def profile_layers(encoder):return (math.ceil(len(encoder.blocks)/3)-1,math.ceil(2*len(encoder.blocks)/3)-1)


class BatchMaskBank:
    """Pre-sample per-image masks once, then reuse exact slices in both passes."""
    def __init__(self,batch,seeds,npred=4,input_size=224,patch_size=14,min_keep=10):
        from src.masks.multiblock import MaskCollator
        self.masks={};self.seeds={};self.batch=batch;self.npred=npred
        for family,requested_seed in enumerate(seeds):
            for attempt in range(100):
                seed=int(requested_seed)+attempt*1000003
                collator=MaskCollator(input_size=(input_size,input_size),patch_size=patch_size,
                    enc_mask_scale=(.85,1.),pred_mask_scale=(.15,.2),aspect_ratio=(.75,1.5),
                    nenc=1,npred=npred,min_keep=min_keep,allow_overlap=False)
                collator._itr_counter.value=seed-1
                with torch.random.fork_rng(devices=[]):
                    torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
                    _,contexts,targets=collator([(torch.empty(0),0)]*batch)
                # Upstream can relax exclusion constraints after repeated retries.
                # Reject those episodes instead of silently exposing target patches.
                overlap=any(bool((context[:,:,None]==target[:,None,:]).any())
                            for context in contexts for target in targets)
                if not overlap:break
            else:raise RuntimeError('Could not sample disjoint per-image masks')
            self.masks[family]=(contexts,targets);self.seeds[family]=seed

    def get(self,family,batch,device,offset=0):
        if offset<0 or offset+batch>self.batch:raise ValueError('Mask slice outside episode')
        context,target=self.masks[family]
        return ([m[offset:offset+batch].to(device) for m in context],
                [m[offset:offset+batch].to(device) for m in target])

    def receipt(self):
        return dict(generator='Pinned official per-image masks, reject relaxed overlap',batch=self.batch,npred=self.npred,
                    seeds=self.seeds,context_lengths={k:[m.shape[1] for m in c] for k,(c,t) in self.masks.items()})


def foundation_profiles(encoder,predictor,images,families,bank,offset=0):
    captured={};handles=[];indices=profile_layers(encoder)
    for index in indices:
        def hook(_module,_input,output,key=index):captured[key]=output.mean(1)
        handles.append(encoder.blocks[index].register_forward_hook(hook))
    try:full=encoder(images).mean(1)
    finally:
        for handle in handles:handle.remove()
    views=[full]+[captured[index] for index in indices]
    for family in families:
        context,target=bank.get(family,len(images),images.device,offset)
        tokens=encoder(images,context)
        predictions=predictor(tokens,context,target)
        # Upstream concatenates target families along the batch axis, not the
        # patch axis. Preserve four distinct predictive readouts in the game.
        predictions=predictions.reshape(len(target),len(images),predictions.shape[1],predictions.shape[2]).mean(2).transpose(0,1)
        views.append(tokens.mean(1));views.extend(predictions.unbind(1))
    return torch.stack(views,dim=1)
