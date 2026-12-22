"""Generate intermediate releases along horizon-independent training trajectories."""
from pathlib import Path
from textwrap import indent
for mod in ('baselines','cross'):
    path=Path('review/'+mod+'.py')
    src=path.read_text()
    if 'def emit_prefix' in src:continue
    a=src.index('    '+('optimization_runtime' if mod=='cross' else 'runtime')+'=elapsed+time.perf_counter()-started')
    b=src.index('    print(json.dumps(report,indent=2))',a)
    code=src[a:b]
    # Save model, heads and parameter change diagnostics at the actual step.
    prefix="""        if step+1 in prefixes:
            def emit_prefix():
                import shutil
                name=prefixes[step+1]
                out=Path('review_run/models')/name
                out.mkdir(exist_ok=True,parents=True)
                receipt=out/'report.json'
                parent=Path('review_run/models')/parent_name
                for file in ('loss.jsonl','cmd.json'):shutil.copyfile(parent/file,out/file)
                args=argparse.Namespace(**vars(parent_args))
                args.steps=step+1
                args.name=name
                if hasattr(args,'output'):args.output=str(out)
                args.shared_trajectory=parent_name
"""+indent(code,'            ')+"""            emit_prefix()
"""
    src=src[:a]+prefix+src[a:]
    src=src.replace('    for step in range(start,args.steps):', '''    parent_args=args
    parent_name=args.name
    prefixes={int(k):v for k,v in json.loads(os.getenv("PREFIXES","{}")).items()}
    assert not prefixes or (getattr(args,'method',None)!='scrub' and all(0<t<args.steps for t in prefixes))
    for step in range(start,args.steps):''')
    path.write_text(src)
# Keep saliency estimation at the original two images per chunk.
p=Path('review/baselines.py')
s=p.read_text().replace('mask=saliency(system,heads,ds,fi,out,args.microbatch)','mask=saliency(system,heads,ds,fi,out,2)')
s=s.replace('        def objective(values):','''        if args.method=='scar':
            targets_for_step=[]
            for i in range(3):
                assignment=stats['assignments'][i,chosen]
                targets_for_step.append((stats['means'][i,assignment].cuda(),stats['precision'][i,assignment].cuda()))
        def objective(values):''').replace("assignment=stats['assignments'][i,chosen];mean=stats['means'][i,assignment].cuda();precision=stats['precision'][i,assignment].cuda()","mean,precision=targets_for_step[i]")
s=s.replace('        loss,_=cached_profile_backward(','''        from review.singlepass import independent_backward
        loss,_=independent_backward(''').replace('objective_parameters=heads.parameters(),with_offsets=True)', 'objective_parameters=heads.parameters(),with_offsets=True,check=(step==0))')
p.write_text(s)
p=Path('review/recover.py')
s=p.read_text().replace('from cpt_jepa.gradient_cache import cached_profile_backward','from review.singlepass import independent_backward').replace('loss,_=cached_profile_backward(', 'loss,_=independent_backward(').replace('objective_parameters=heads.parameters(),with_offsets=True)','objective_parameters=heads.parameters(),with_offsets=True,check=(step==0))')
p.write_text(s)
for mod in ('baselines','cross'):
    p=Path('review/'+mod+'.py')
    s=p.read_text().replace('    if receipt.exists():print(receipt.read_text());return','''    if receipt.exists():print(receipt.read_text());return
    from review.reuse import reuse
    if reuse(args):return''')
    p.write_text(s)
