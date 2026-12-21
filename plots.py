from pathlib import Path
Path("figures").mkdir(exist_ok=True)
import numpy as np, json, glob
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'serif','font.size':8,'axes.titlesize':8.5,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.55,'lines.linewidth':1.35,'pdf.fonttype':42,'xtick.major.size':2,'ytick.major.size':2,'legend.frameon':False})
ds=['tinyimagenet','food101','sun397']
names=['Tiny ImageNet','Food-101','SUN397']
def read(p):return json.load(open(p))
def save(n):plt.savefig('figures/'+n+'.pdf',bbox_inches='tight',pad_inches=.035);plt.savefig('figures/'+n+'.png',bbox_inches='tight',dpi=128);plt.close()
fig,ax=plt.subplots(2,3,figsize=(5.45,2.92),sharex=True,sharey='row')
for j,d in enumerate(ds):
 for m,col,ls,label in [('noRank','.48','--','Without rank loss'),('rank','k','-','CROSS-JEPA')]:
  runs=[[json.loads(l) for l in open(p)] for p in sorted(glob.glob('logs/v2/'+d+'-'+m+'-*/loss.jsonl'))]
  assert len(runs)==3
  for i,key in enumerate(['margin','rank']):
   a=ax[i,j];x=np.arange(5,161,10);v=np.array([[r[key] for r in run] for run in runs]).reshape(3,16,10).mean(-1)
   a.fill_between(x,v.min(0),v.max(0),color=col,alpha=.14,lw=0);a.plot(x,v.mean(0),ls,c=col,label=label);a.grid(axis='y',alpha=.25,lw=.4);a.set_xticks([0,80,160]);a.set_xlim(0,160)
   if i==0:a.set_title(names[j]);a.set_yscale('log')
   else:a.set_ylim(0,1);a.set_xlabel('Update',labelpad=1)
   if not j:a.set_ylabel(['Margin loss','Rank loss'][i])
fig.legend(*ax[0,0].get_legend_handles_labels(),loc='upper center',ncol=2,bbox_to_anchor=(.54,1.015))
fig.subplots_adjust(left=.12,right=.98,wspace=.15,hspace=.17,top=.815,bottom=.14);save('training')
fig,ax=plt.subplots(1,3,figsize=(5.5,1.87),sharey=True)
for j,d in enumerate(ds):
 a=ax[j]
 for m,c,marker,off in [('noRank','.5','s',-.095),('rank','k','o',.095)]:
  z=np.array([[read(p)['readouts'][b]['fresh_after']['forget']*100 for b in ['context','target','predictor']] for p in sorted(glob.glob(f'logs/whole_classification/{d}-{m}-s*-holdout/report.json'))])
  print(d,m,z.mean(0).round(2))
  if m=='noRank':prev=z
  else:
   for u in range(3):a.plot([u-.095,u+.095],[prev[:,u].mean(),z[:,u].mean()],c='.65',lw=.9,zorder=0)
  a.errorbar(np.arange(3)+off,z.mean(0),yerr=z.std(0,ddof=1),color=c,fmt=marker,ms=4,capsize=2,lw=.8,label='CROSS-JEPA' if m=='rank' else 'Without rank loss')
 a.set_title(names[j]);a.set_xticks(range(3),['Context','Target','Pred.'],fontsize=7);a.set_xlim(-.48,2.48);a.set_ylim(0,100);a.grid(axis='y',alpha=.25)
ax[0].set_ylabel('Fresh FA (%)');fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=2,bbox_to_anchor=(.54,1.05));fig.subplots_adjust(wspace=.1,top=.72,left=.105,right=.995);save('branches')
fig,ax=plt.subplots(1,2,figsize=(5.45,1.92))
x=np.linspace(-4,4,501)
for y,ls,c,l in [(np.tanh(x)**2,'--','.45','Pair'),(x*x/4,':','.25','Mean gap'),(.65*np.tanh(x)**2+.35*x*x/4,'-','k','Combined')]:
 ax[0].plot(x,y,ls,color=c,label=l);ax[1].plot(x,np.gradient(y,x),ls,color=c)
for a,t in zip(ax,['Penalty','Derivative']):
 a.set_xlabel('Standardized score difference',labelpad=1);a.set_title(t);a.axhline(0,color='.6',lw=.45);a.axvline(0,color='.6',lw=.45);a.set_xlim(-3.2,3.2);a.set_xticks([-3,-2,-1,0,1,2,3])
fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.51,1.08));fig.subplots_adjust(left=.07,right=.99,wspace=.25,top=.75,bottom=.23);save('penalty')
fig,ax=plt.subplots(1,2,figsize=(5.48,2.24))
for a,h,title in zip(ax,['fixed_after','fresh_after'],['Original classifier','Refitted classifier']):
 z=np.full((10,10),np.nan)
 for t in range(10):
  data=[read(p)['readouts'] for p in glob.glob(f'logs/studies/sequential/*stage{t+1}/holdout/report.json')]
  for i in range(t+1):z[i,t]=np.mean([b[h]['per_forget_class'][str(i)] for r in data for b in r.values()])*100
 print(title,'first',np.diag(z).round(1),'last',z[:,-1].round(1))
 im=a.imshow(z,vmin=0,vmax=100,cmap='Greys',aspect='auto');a.set_title(title);a.set_xticks([0,2,4,6,9],[1,3,5,7,10]);a.set_yticks([0,2,4,6,9],[1,3,5,7,10]);a.set_xlabel('Request completed',labelpad=1)
 for i in range(10):
  for t in range(i,10):a.text(t,i,str(round(z[i,t])),ha='center',va='center',fontsize=5.8,color='white' if z[i,t]>52 else 'black')
ax[0].set_ylabel('Class in request order');fig.subplots_adjust(left=.08,right=.99,top=.88,bottom=.19,wspace=.2);save('history')
