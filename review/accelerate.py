from pathlib import Path
def change(mod,pairs):
    p=Path('review/'+mod+'.py');s=p.read_text()
    for a,b in pairs:
        assert s.count(a)==1,(mod,a)
        s=s.replace(a,b)
    p.write_text(s)
before='    parent_args=args'
def init(depth,condition):
    return ('    from review.frozen_cache import Reference\n    cache=Reference(args.seed==0 and ('+condition+'),args.microbatch,'+str(depth)+')\n'+before)
change('cross',[(before,init(True,"len(forget)==1 and (variant!='locked' or forget[0]==0)")),
('''        teacher=[]
        with torch.no_grad():
            for offset in range(nf,len(images),args.microbatch):
                with torch.autocast('cuda',dtype=torch.bfloat16):teacher.append(system_profiles(reference,images[offset:offset+args.microbatch],families,bank,offset).float())
        teacher=torch.cat(teacher)''','''        def reference_batch():
            teacher=[]
            with torch.no_grad():
                for offset in range(nf,len(images),args.microbatch):
                    with torch.autocast('cuda',dtype=torch.bfloat16):teacher.append(system_profiles(reference,images[offset:offset+args.microbatch],families,bank,offset).float())
            return torch.cat(teacher)
        teacher=cache.get(images[nf:],bank,nf,reference_batch)''')])
change('baselines',[(before,init(False,"FCLASS==0 and args.method in ('scar','bad_teacher','scrub')")),
('    def read_teacher(images,offset,bank,model,head):','    def frozen_values(images,offset,bank,model):'),
('        return head(torch.cat(values)).detach()', '''        return torch.cat(values)
    def read_teacher(images,offset,bank,model,head):
        def compute():return frozen_values(images,offset,bank,model)
        x=cache.get(images,bank,offset,compute) if model is reference else compute()
        return head(x).detach()''')])
for mod in ['cross','baselines','recover']:
    p=Path('review/'+mod+'.py');s=p.read_text()
    s=s.replace('from cpt_jepa.whole_jepa import ', 'from review.strict_load import load_system\nfrom cpt_jepa.whole_jepa import ').replace('import load_system,','import ').replace('WholeJEPA,load_system,','WholeJEPA,')
    if mod!='recover':s=s.replace('write_json(receipt,report)',"report['reference_cache']=dict(hits=cache.hits,misses=cache.misses);write_json(receipt,report)")
    p.write_text(s)
change('baselines',[
('        bank=MaskBank(families=(0,1));x=embeddings(reference,ds,ids,out/\'cache-calibration\',PRISTINE_HASH,bank);y=np.array(ds.targets)[ids]',"""        source=Path('/base/artifacts/whole_source')/dataset
        if FCLASS and (source/'scar-statistics.pth.tar').exists() and (source/'cache-calibration').is_dir():
            from review.scar_reuse import derive
            return derive(source,ids,np.asarray(ds.targets)[ids],FCLASS)
        bank=MaskBank(families=(0,1));x=embeddings(reference,ds,ids,out/'cache-calibration',PRISTINE_HASH,bank);y=np.array(ds.targets)[ids]""")])
change('baselines',[(f"stats['{k}'][i,{j}]",f"stats['{k}'][i][{j}]") for k,j in [('assignments','chosen'),('means','assignment'),('precision','assignment')]])
# Bad Teacher keeps a second frozen network in VRAM. Split only the forward/backward work.
change('baselines',[('def _run(args):',"""def _run(args):
    if args.method=='bad_teacher':
        args.microbatch=min(args.microbatch,3)
        print('Bad Teacher microbatch',args.microbatch,flush=True)""")])
