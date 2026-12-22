import json,random,sys
names=json.load(open(sys.argv[1]))
rng=random.Random(20261222)
groups={}
for d in ['tinyimagenet','food101','sun397']:
    a=names[d]
    groups[d]={str(i):a[i] for i in [0]+rng.sample(range(1,len(a)),10)}
print(json.dumps(dict(classes=groups,draw_seed=20261222,original_seeds=[0,1,2],new_seeds=[0],
 methods=['salun','scrub','scar','retain_ft','cross','neggrad_plus','bad_teacher','gradient_ascent','sure','leace'],
 steps=[40,100,160],lr=[3e-6,1e-5,3e-5],batch=[24,96],max_drop_pp=3,bootstrap_seed=829,replicates=20000),indent=2))
