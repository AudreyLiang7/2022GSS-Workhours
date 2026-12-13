"""Reproducible additions: work status, age curvature and the poster matrix."""
from pathlib import Path
import os, json, shutil
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'tmp/mplcache'))
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze import features, fit_hc3, contrast

def main():
    d=pd.read_csv(ROOT/'data/analysis_2022.csv')
    tr=d[d.split.eq('train')].copy()
    p=pd.read_csv(ROOT/'results/diagnostics/tables/test_workers.csv')
    X=features(tr,tr.age.mean())
    A=X.assign(part_time=tr.wrkstat.eq(2).astype(float))
    B=features(p,tr.age.mean()).assign(part_time=p.wrkstat.eq(2).astype(float))
    b,cov,df=fit_hc3(A,tr.hours_last_week)
    p['status_diagnostic_prediction']=B.to_numpy()@b
    y=p.hours_last_week.to_numpy();rng=np.random.default_rng(341)
    ix=rng.integers(0,len(p),(4000,len(p)))
    rows=[]
    for label,col in [('Original regression','Linear regression'),('Regression + work status','status_diagnostic_prediction')]:
        e=p[col].to_numpy()-y;be=e[ix];by=y[ix]
        br=1-(be**2).sum(axis=1)/((by-by.mean(axis=1)[:,None])**2).sum(axis=1)
        rows.append(dict(Model=label,MAE=float(abs(e).mean()),RMSE=float(np.sqrt((e**2).mean())),
            R_squared=float(1-(e**2).sum()/((y-y.mean())**2).sum()),
            R_squared_low=float(np.quantile(br,.025)),R_squared_high=float(np.quantile(br,.975)),test_n=len(p)))
    metrics=pd.DataFrame(rows);metrics.to_csv(ROOT/'results/tables/work_status_model_comparison.csv',index=False)
    p.to_csv(ROOT/'results/diagnostics/tables/test_workers.csv',index=False)
    coefs=pd.DataFrame(dict(term=A.columns,estimate=b));coefs.to_csv(ROOT/'results/tables/work_status_coefficients.csv',index=False)
    original_b,original_cov,original_df=fit_hc3(X,tr.hours_last_week)
    v=np.zeros(X.shape[1]);v[list(X.columns).index('age_squared')]=1
    age_est=contrast(v,original_b,original_cov,original_df)
    age={'age_squared_estimate':age_est[0],'CI_low':age_est[1],'CI_high':age_est[2],
         'turning_age':float(tr.age.mean()-original_b[list(X.columns).index('age_centered')]/(2*age_est[0])),
         'interpretation':'Age and hours worked last week show a curved association, with lower fitted hours at older ages. The original regression already includes age squared.'}
    pairs=[]
    for a,c in [('hours_last_week','autonomy'),('hours_last_week','job_satisfaction'),('autonomy','job_satisfaction')]:
        r=float(pearsonr(d[a],d[c])[0]);half=norm.ppf(.975)/np.sqrt(len(d)-3)
        lo,hi=np.tanh(np.arctanh(r)+np.array([-half,half]))
        pairs.append(dict(variable_1=a,variable_2=c,r=r,CI_low=float(lo),CI_high=float(hi),n=len(d)))
    pd.DataFrame(pairs).to_csv(ROOT/'results/tables/poster_correlations.csv',index=False)
    summary={'models':rows,'age':age,'correlations':pairs,'interpretation':'Exploratory extension evaluated on the existing held-out split after inspecting original errors. Work status is measured contemporaneously with hours. These are associations, not causal effects or an independently validated model selection result.'}
    (ROOT/'results/revision_summary.json').write_text(json.dumps(summary,indent=2))
    # Curved adjusted age association, retaining every training worker.
    ages=np.linspace(tr.age.min(),tr.age.max(),160)
    scenario=pd.DataFrame(dict(age=ages,education_years=tr.education_years.mean(),autonomy=1,job_satisfaction=1))
    z=features(scenario,tr.age.mean()).to_numpy()@original_b
    fig,ax=plt.subplots(figsize=(7,4.5))
    ax.scatter(tr.age,tr.hours_last_week,s=12,alpha=.18,c='#176c91',edgecolors='none')
    ax.plot(ages,z,color='#c15d24',lw=2.5)
    ax.set(xlabel='Age (years)',ylabel='Hours worked last week',title='Age and work hours show a curved association')
    ax.text(.02,.02,'Curve: original regression; most autonomy, very satisfied, mean education.\nDots: all training workers. Adjusted association, not a causal effect.',transform=ax.transAxes,fontsize=8)
    fig.tight_layout();fig.savefig(ROOT/'results/figures/age_hours_curve.png',dpi=180);plt.close(fig)
    print(metrics.round(4).to_string(index=False));print(json.dumps(age,indent=2))

if __name__=='__main__':main()
