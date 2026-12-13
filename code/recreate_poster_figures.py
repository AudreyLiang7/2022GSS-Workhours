"""Recreate the figures shown on my poster."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'poster_figures'
OUT.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(ROOT/'data'/'analysis_2022.csv')
p=pd.read_csv(ROOT/'results/diagnostics/tables/test_workers.csv')
cells=pd.read_csv(ROOT/'results/tables/adjusted_cell_means.csv')
status=pd.read_csv(ROOT/'results/diagnostics/tables/work_status_diagnostic.csv')
regions=pd.read_csv(ROOT/'results/tables/regional_analysis.csv')
differences=pd.read_csv(ROOT/'results/tables/paired_model_differences.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
    'axes.spines.top':False,'axes.spines.right':False})
BLUE='#082F73';ORANGE='#C15D24'
index=[];seed=340

def jitter(n,width):
    global seed
    values=[]
    for _ in range(n):
        seed=(1664525*seed+1013904223) % 2**32
        values.append((seed/2**32-.5)*width)
    return np.asarray(values)

def save(fig,name,panel,table):
    fig.tight_layout()
    fig.savefig(OUT/(name+'.png'),dpi=200,bbox_inches='tight')
    plt.close(fig)
    index.append({'file':'results/poster_figures/'+name+'.png','poster_panel':panel,'source_table':table})

for model,name in [('Linear regression','prediction_regression'),('Decision tree','prediction_tree'),('Random forest','prediction_forest')]:
    fig,ax=plt.subplots(figsize=(5,5))
    ax.scatter(p[model],p.hours_last_week,s=15,alpha=.4,color=BLUE,edgecolors='none')
    ax.plot([0,90],[0,90],color='grey',ls='--',label='Perfect prediction')
    ax.set(xlim=(0,90),ylim=(0,90),xlabel='Predicted hours',ylabel='Observed hours last week',title=model)
    ax.set_aspect('equal');ax.legend(fontsize=8,frameon=False)
    save(fig,name,model,'results/diagnostics/tables/test_workers.csv')

fig,ax=plt.subplots(figsize=(8,5))
for key,color,offset in [('observed','#555555',-.14),('predicted',BLUE,.14)]:
    values=p.hours_last_week if key=='observed' else p['Linear regression']
    ax.scatter(p.wrkstat+offset+jitter(len(p),.18),values,s=11,alpha=.23,color=color,edgecolors='none')
    ax.errorbar(status.code+offset,status[key],
        yerr=[status[key]-status[key+'_low'],status[key+'_high']-status[key]],
        fmt='o' if key=='observed' else 'D',color=color,ms=8,capsize=4,lw=2,label=key.capitalize())
ax.set_xticks([1,2],['Full time\n(n=292)','Part time\n(n=57)'])
ax.set(xlim=(.5,2.5),ylim=(-2,92),ylabel='Hours last week',title='Individual hours and model predictions by work status')
ax.legend(frameon=False)
save(fig,'work_status_individuals','Work status: individuals and means','results/diagnostics/tables/work_status_diagnostic.csv')

fig,ax=plt.subplots(figsize=(8,4.5))
y=p.hours_last_week.to_numpy();error=p['Linear regression'].to_numpy()-y
ax.scatter(y,error,s=18,alpha=.4,color=BLUE,edgecolors='none')
mean=float(d.loc[d.split.eq('train'),'hours_last_week'].mean())
ax.plot([0,90],[mean,mean-90],color=ORANGE,label='Constant-mean reference')
ax.axhline(0,color='grey',lw=.8)
ax.set(xlim=(0,90),ylim=(-60,60),xlabel='Observed hours last week',ylabel='Predicted minus observed hours',title='Individual errors and a negative control')
ax.legend(frameon=False)
save(fig,'individual_errors_reference','Supplement only: individual errors and a negative control','results/diagnostics/tables/test_workers.csv')

train=d[d.split.eq('train')]
names=['Very satisfied','Moderately satisfied','A little dissatisfied','Very dissatisfied']
for s in range(1,5):
    raw=train[train.job_satisfaction.eq(s)];g=cells[cells.satisfaction.eq(s)]
    fig,ax=plt.subplots(figsize=(6,4.5))
    ax.scatter(raw.autonomy+jitter(len(raw),.48),raw.hours_last_week,s=12,alpha=.27,color='#73818A',edgecolors='none')
    ax.errorbar(g.autonomy,g.adjusted_hours,
        yerr=[g.adjusted_hours-g.CI_low,g.CI_high-g.adjusted_hours],fmt='o-',color=BLUE,capsize=4,ms=6)
    ax.set_xticks([1,2,3,4],[f'Most\n1\n(n={int(g.iloc[0].n)})',f'2\n(n={int(g.iloc[1].n)})',
        f'3\n(n={int(g.iloc[2].n)})',f'Least\n4\n(n={int(g.iloc[3].n)})'])
    ax.set(xlim=(.5,4.5),ylim=(-3,100),xlabel='Autonomy code',ylabel='Hours last week',title=names[s-1])
    save(fig,f'interaction_satisfaction_{s}',names[s-1],'results/tables/adjusted_cell_means.csv')

labels=[f'{r.label}\nn={r.n}; test n={r.test_n}' for r in regions.itertuples()]
fig,ax=plt.subplots(figsize=(7,4.5))
ax.scatter(d.hours_last_week,5-d.region+jitter(len(d),.36),s=9,alpha=.24,color='#73818A',edgecolors='none')
ax.scatter(regions.weighted_mean_hours,5-regions.region,color=BLUE,s=40)
ax.set_yticks([4,3,2,1],labels)
ax.set(xlim=(-2,92),ylim=(.5,4.5),xlabel='Observed hours last week',title='Individual work hours by region')
save(fig,'regional_individuals','Regional individual observations','data/analysis_2022.csv')

for name,key,lo,hi,title,xlabel,color,limits in [
    ('regional_weighted_means','weighted_mean_hours','CI_low','CI_high','Weighted regional means','Hours (95% design CI)',BLUE,(35,45)),
    ('regional_model_bias','test_bias','bias_low','bias_high','Regional linear-model bias','Predicted minus observed hours (95% bootstrap CI)',ORANGE,(-5,5))]:
    fig,ax=plt.subplots(figsize=(7,4.5))
    ax.errorbar(regions[key],5-regions.region,
        xerr=[regions[key]-regions[lo],regions[hi]-regions[key]],fmt='o',color=color,capsize=4)
    if key=='test_bias':ax.axvline(0,color='grey',ls='--')
    ax.set_yticks([4,3,2,1],labels);ax.set(xlim=limits,ylim=(.5,4.5),xlabel=xlabel,title=title)
    save(fig,name,title,'results/tables/regional_analysis.csv')

fig,ax=plt.subplots(figsize=(7,3.5))
ax.errorbar(differences.RMSE_change,[3,2,1],
    xerr=[differences.RMSE_change-differences.CI_low,differences.CI_high-differences.RMSE_change],fmt='o',color=BLUE,capsize=4)
ax.set_yticks([3,2,1],['Linear regression','Decision tree','Random forest'])
ax.axvline(0,color='grey',ls='--');ax.set_xlabel('RMSE change vs mean baseline (hours), 95% paired bootstrap CI')
save(fig,'rmse_model_comparison','Paired model comparison','results/tables/paired_model_differences.csv')
index.extend([{'file':'figures/showmydata/'+name+'.png','poster_panel':label,'source_table':'data/showmydata_input.csv'} for name,label in [('pearson','Original-scale matrix (poster)'),('spearman','Rank matrix (supplement)'),('hours_autonomy_satisfaction','Three-variable hours matrix (poster)')]])
pd.DataFrame(index).to_csv(ROOT/'figures/FIGURE_INDEX.csv',index=False)
print(f'Recreated {len(index)} poster plot panels in {OUT}')
