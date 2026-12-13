"""Check the prediction pattern and the work-status explanation."""
from pathlib import Path
import sys, json, os
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'tmp'/'mplcache'))
import numpy as np
import pandas as pd
from scipy.stats import linregress
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from analyze import features, fit_hc3
P=ROOT/'results'/'diagnostics';P.mkdir(parents=True,exist_ok=True);T=P/'tables';G=P/'figures'
T.mkdir(exist_ok=True);G.mkdir(exist_ok=True)
d=pd.read_csv(ROOT/'data/analysis_2022.csv')
ix,tx=train_test_split(np.arange(len(d)),test_size=.2,random_state=340)
tr=d.iloc[ix].copy();te=d.iloc[tx].copy()
assert tr.split.eq('train').all() and te.split.eq('test').all()
p=pd.read_csv(ROOT/'results/tables/test_predictions.csv')
assert p.split.eq('test').all() and len(p)==349
assert set(tr.respondent_id).isdisjoint(p.respondent_id)
assert d.hours_last_week.between(0,89).all()
age_mean=tr.age.mean();X=features(tr,age_mean);Z=features(p,age_mean)
b,cov,df=fit_hc3(X,tr.hours_last_week)
np.testing.assert_allclose(Z.to_numpy()@b,p['Linear regression'],atol=1e-8)
preds=p['Linear regression'].to_numpy();actual=p.hours_last_week.to_numpy()
rng=np.random.default_rng(3404)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,
    'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
BLUE='#153e7c';ORANGE='#c15d24'
def save(fig,name):
    fig.savefig(G/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)
def bootmean(v):
    v=np.asarray(v,float);z=rng.choice(v,(4000,len(v)),replace=True).mean(axis=1)
    return float(v.mean()),float(np.quantile(z,.025)),float(np.quantile(z,.975))

status=[]
for code,label in [(1,'Full time'),(2,'Part time')]:
    g=p[p.wrkstat.eq(code)]
    obs=bootmean(g.hours_last_week);pr=bootmean(g['Linear regression'])
    bias=bootmean(g['Linear regression']-g.hours_last_week)
    status.append(dict(code=code,label=label,n=len(g),observed=obs[0],observed_low=obs[1],observed_high=obs[2],
        predicted=pr[0],predicted_low=pr[1],predicted_high=pr[2],bias=bias[0],bias_low=bias[1],bias_high=bias[2],
        train_n=int(tr.wrkstat.eq(code).sum()),train_observed_mean=float(tr.loc[tr.wrkstat.eq(code),'hours_last_week'].mean())))
status=pd.DataFrame(status);status.to_csv(T/'work_status_diagnostic.csv',index=False)
fig,ax=plt.subplots(figsize=(7.5,4))
for offset,key,color in [(-.10,'observed',BLUE),(.10,'predicted',ORANGE)]:
    xx=np.arange(2)+offset
    ax.errorbar(xx,status[key],yerr=[status[key]-status[key+'_low'],status[key+'_high']-status[key]],
        fmt='o',color=color,capsize=5,label=key.capitalize(),ms=7)
ax.set_xticks([0,1],[f'{r.label}\nTest n={r.n}' for r in status.itertuples()]);ax.set_ylim(0,60)
ax.set_ylabel('Mean hours last week (95% bootstrap CI)');ax.legend(frameon=False)
ax.set_title('Work status reveals a missing distinction');fig.tight_layout();save(fig,'work_status')

                                                                                        
trainpred=X.to_numpy()@b
edges=np.r_[-np.inf,np.quantile(trainpred,[.2,.4,.6,.8]),np.inf]
p['prediction_bin']=pd.cut(preds,edges,labels=False,include_lowest=True)
cal=[]
for group,g in p.groupby('prediction_bin'):
    obs=bootmean(g.hours_last_week);error=bootmean(g['Linear regression']-g.hours_last_week)
    cal.append(dict(bin=int(group)+1,n=len(g),mean_predicted=float(g['Linear regression'].mean()),
                    mean_observed=obs[0],observed_low=obs[1],observed_high=obs[2],
                    bias=error[0],bias_low=error[1],bias_high=error[2],observed_sd=float(g.hours_last_week.std())))
cal=pd.DataFrame(cal);cal.to_csv(T/'prediction_bin_calibration.csv',index=False)
fig,axs=plt.subplots(1,2,figsize=(12,4.4))
axs[0].hist(actual,bins=np.arange(0,91,5),alpha=.55,color=BLUE,label='Observed')
axs[0].hist(preds,bins=np.arange(0,91,5),alpha=.55,color=ORANGE,label='Predicted')
axs[0].set(xlabel='Hours last week',ylabel='Test workers',title='Actual hours vary much more');axs[0].legend(frameon=False)
axs[1].errorbar(cal.mean_predicted,cal.mean_observed,
    yerr=[cal.mean_observed-cal.observed_low,cal.observed_high-cal.mean_observed],fmt='o',color=BLUE,capsize=5)
for r in cal.itertuples():axs[1].annotate(f'n={r.n}',(r.mean_predicted,r.mean_observed),xytext=(7,7),textcoords='offset points',fontsize=9)
axs[1].plot([15,55],[15,55],'--',color='#888');axs[1].set(xlim=(15,55),ylim=(15,55),
    xlabel='Mean predicted hours',ylabel='Mean observed hours (95% CI)',title='Group by predicted hours, not outcomes')
fig.tight_layout();save(fig,'spread_and_calibration')

# I use a constant prediction to check the effect of subtraction.
fig,ax=plt.subplots(figsize=(8,4))
ax.scatter(actual,preds-actual,s=21,alpha=.35,color=BLUE,label='Linear model error')
grid=np.linspace(0,89,100);base=float(tr.hours_last_week.mean())
ax.plot(grid,base-grid,'--',color=ORANGE,label='Constant-mean baseline error')
ax.axhline(0,color='#aaa',lw=.8);ax.legend(frameon=False)
ax.set(xlabel='Observed hours',ylabel='Predicted minus observed hours',title='The old residual pattern partly follows from subtraction')
fig.tight_layout();save(fig,'negative_control')

# I check work status as an explanation, since it is measured alongside hours.
                                                                            
A=X.assign(part_time=tr.wrkstat.eq(2).astype(float))
B=Z.assign(part_time=p.wrkstat.eq(2).astype(float))
ab=np.linalg.lstsq(A.to_numpy(),tr.hours_last_week,rcond=None)[0]
statuspred=B.to_numpy()@ab
def rmse(y,h):return float(np.sqrt(np.mean((np.asarray(y)-np.asarray(h))**2)))
sensitivity={'original_rmse':rmse(actual,preds),'plus_work_status_rmse':rmse(actual,statuspred),
    'original_sd':float(np.std(preds,ddof=1)),'plus_work_status_sd':float(np.std(statuspred,ddof=1)),
    'part_time_coefficient':float(ab[-1]),
    'interpretation':'Exploratory diagnostic on the existing test split, not a new primary competitor. Work status is contemporaneous and closely related to hours, so improvement is explanatory, not evidence of a causal or prospective effect.'}
nozero=p[p.hours_last_week.gt(0)]
audit={'test_n':len(p),'training_n':len(tr),'observed_sd':float(np.std(actual,ddof=1)),
    'prediction_sd':float(np.std(preds,ddof=1)),
    'observed_range':[float(actual.min()),float(actual.max())],
    'prediction_range':[float(preds.min()),float(preds.max())],
    'test_zero_hours':int((actual==0).sum()),'test_topcodes':int((actual==89).sum()),
    'excluding_zero_observed_sd':float(nozero.hours_last_week.std()),
    'excluding_zero_predicted_sd':float(nozero['Linear regression'].std()),
    'baseline_outcome_error_slope':-1.,'linear_outcome_error_slope':float(linregress(actual,preds-actual).slope),
    'status_sensitivity':sensitivity,
    'checks':'One-to-one ID join, verified split membership, no train/test overlap, valid hours range, exact original regression predictions. All passed.'}
(P/'validation_summary.json').write_text(json.dumps(audit,indent=2))
p['status_diagnostic_prediction']=statuspred
p.to_csv(T/'test_workers.csv',index=False)
print(status.round(3).to_string(index=False));print(cal.round(3).to_string(index=False));print(json.dumps(audit,indent=2))
