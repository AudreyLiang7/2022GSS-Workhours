"""Compare my three models and see where their predictions go wrong."""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'tmp'/'mplcache'))
import json
import numpy as np
import pandas as pd
from scipy.stats import t, f
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, plot_tree, export_text
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from prepare_data import prepare

FIG = ROOT/'results'/'figures'
TAB = ROOT/'results'/'tables'
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,
    'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold',
    'axes.labelcolor':'#243747','text.color':'#172f41','figure.facecolor':'white',
    'savefig.facecolor':'white'})
BLUE='#176c91'
ORANGE='#c66736'
REGIONS={1:'Northeast',2:'Midwest',3:'South',4:'West'}
SAT={1:'Very satisfied',2:'Moderately satisfied',3:'A little dissatisfied',4:'Very dissatisfied'}
AUT={1:'Very true',2:'Somewhat true',3:'Not too true',4:'Not at all true'}
MODELS=['Linear regression','Decision tree','Random forest']
RNG=np.random.default_rng(340)


def save(fig, name):
    fig.savefig(FIG/f'{name}.png',dpi=190,bbox_inches='tight')
    plt.close(fig)


def features(x, age_mean, collapsed=False):
    z=pd.DataFrame({'Intercept':np.ones(len(x))},index=x.index)
    if collapsed:
        z['low_autonomy']=x.autonomy.ge(3).astype(float)
        z['dissatisfied']=x.job_satisfaction.ge(3).astype(float)
        z['interaction']=z.low_autonomy*z.dissatisfied
    else:
        for a in [2,3,4]: z[f'autonomy_{a}']=x.autonomy.eq(a).astype(float)
        for s in [2,3,4]: z[f'satisfaction_{s}']=x.job_satisfaction.eq(s).astype(float)
        for a in [2,3,4]:
            for s in [2,3,4]: z[f'a{a}_s{s}']=z[f'autonomy_{a}']*z[f'satisfaction_{s}']
    z['age_centered']=x.age-age_mean
    z['age_squared']=z.age_centered**2
    z['education_years']=x.education_years
    return z


def fit_hc3(X,y):
    X=np.asarray(X,float); y=np.asarray(y,float)
    assert np.linalg.matrix_rank(X)==X.shape[1]
    inv=np.linalg.inv(X.T@X)
    b=inv@X.T@y
    e=y-X@b
    h=np.einsum('ij,jk,ik->i',X,inv,X)
    score=X*(e/(1-h))[:,None]
    cov=inv@(score.T@score)@inv
    return b,cov,len(y)-X.shape[1]


def contrast(v,b,cov,df):
    est=float(v@b); se=float(np.sqrt(max(0,v@cov@v)))
    half=t.ppf(.975,df)*se
    return est,est-half,est+half,se


def survey_mean(baseline, domain, variable):
    # I keep all survey groups when I calculate a regional interval.
                                                                               
    weights=domain.wtssnrps.to_numpy(float)
    y=domain[variable].to_numpy(float)
    mean=float(np.average(y,weights=weights))
    inf=pd.Series(0.,index=baseline.index)
    inf.loc[domain.index]=weights*(y-mean)/weights.sum()
    totals=baseline.assign(influence=inf).groupby(['vstrat','vpsu']).influence.sum()
    sizes=baseline.groupby('vstrat').vpsu.nunique()
    assert sizes.ge(2).all()
    variance=sum(len(g)/(len(g)-1)*float(((g-g.mean())**2).sum())
                 for _,g in totals.groupby(level='vstrat'))
    se=np.sqrt(variance); df=int((sizes-1).sum()); half=t.ppf(.975,df)*se
    return mean,mean-half,mean+half


def main():
    d,baseline,audit=prepare()
    # I keep the original row order so I can reproduce the forest predictions.
    train_ix,test_ix=train_test_split(np.arange(len(d)),test_size=.2,random_state=340)
    train=d.iloc[train_ix].copy(); test=d.iloc[test_ix].copy()
    assert train.split.eq('train').all() and test.split.eq('test').all()
    assert len(train)==1395 and len(test)==349
    # I keep the same test workers in the same order.
    pred=test.copy()
    assert set(pred.respondent_id)==set(test.respondent_id)
    y=pred.hours_last_week.to_numpy()
    age_mean=float(train.age.mean())
    X=features(train,age_mean)
    b,cov,df=fit_hc3(X,train.hours_last_week)
    pred['Mean baseline']=float(train.hours_last_week.mean())
    pred['Linear regression']=features(pred,age_mean).to_numpy()@b
    pcols=['autonomy','job_satisfaction','age','education_years']
                                                                              
    tree=DecisionTreeRegressor(max_depth=3,min_samples_leaf=30,random_state=340)
    tree.fit(train[pcols],train.hours_last_week)
    forest=RandomForestRegressor(n_estimators=400,max_features=1.,min_samples_leaf=15,
                                random_state=340,n_jobs=1)
    forest.fit(train[pcols],train.hours_last_week)
    for name,m in [('Decision tree',tree),('Random forest',forest)]:
        pred[name]=m.predict(pred[pcols])
    pred.to_csv(TAB/'test_predictions.csv',index=False)

    # I resample the same test workers for each model, without refitting.
    rng=np.random.default_rng(341)
    ix=rng.integers(0,len(pred),(4000,len(pred)))
    rows=[]; differences=[]
    for name in ['Mean baseline',*MODELS]:
        p=pred[name].to_numpy(); e=p-y
        rmse=float(np.sqrt(np.mean(e**2))); mae=float(np.mean(abs(e)))
        boot_rmse=np.sqrt(np.mean(e[ix]**2,axis=1))
        boot_mae=np.mean(abs(e[ix]),axis=1)
        i,j=np.triu_indices(len(y),1); mask=y[i]!=y[j]
        score=np.sign(y[i]-y[j])*np.sign(p[i]-p[j])
        ci=float(np.mean((score[mask]>0)+.5*(score[mask]==0)))
        rows.append(dict(Model=name,MAE=mae,MAE_low=np.quantile(boot_mae,.025),
            MAE_high=np.quantile(boot_mae,.975),RMSE=rmse,
            RMSE_low=np.quantile(boot_rmse,.025),RMSE_high=np.quantile(boot_rmse,.975),
            C_index=ci,R_squared=1-np.sum(e**2)/np.sum((y-y.mean())**2)))
        if name=='Mean baseline': base_rmse=boot_rmse; base_mae=boot_mae; base_est=rmse; base_mae_est=mae
        else:
            diffs=boot_rmse-base_rmse; mdiffs=boot_mae-base_mae
            differences.append(dict(Model=name,RMSE_change=rmse-base_est,
                CI_low=np.quantile(diffs,.025),CI_high=np.quantile(diffs,.975),
                MAE_change=mae-base_mae_est,MAE_change_low=np.quantile(mdiffs,.025),
                MAE_change_high=np.quantile(mdiffs,.975)))
    metrics=pd.DataFrame(rows); diffs=pd.DataFrame(differences)
    metrics.to_csv(TAB/'model_metrics.csv',index=False)
    diffs.to_csv(TAB/'paired_model_differences.csv',index=False)


                                                                            
    fig,axes=plt.subplots(1,3,figsize=(13,4.6),sharex=True,sharey=True)
    for ax,name in zip(axes,MODELS):
        p=pred[name].to_numpy()
        ax.scatter(p,y,s=23,alpha=.27,color=BLUE,edgecolors='none')
        ax.plot([0,89],[0,89],'--',color=ORANGE,lw=1.3,label='Perfect prediction')
        ax.axvline(40,color='#999999',lw=.8,alpha=.6)
        ax.set(xlim=(-2,92),ylim=(-2,92),xlabel='Predicted hours',title=name)
        ax.set_aspect('equal',adjustable='box')
        ax.grid(alpha=.13)
    axes[0].set_ylabel('Observed hours last week')
    axes[-1].legend(loc='upper left',fontsize=8)
    fig.text(.5,.015,'Same 349 test workers in each panel. Raw points; overlapping observations may coincide.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.055,1,1]);save(fig,'01_predicted_vs_observed')
    fig,ax=plt.subplots(figsize=(6.2,5.1))
    ax.scatter(pred['Linear regression'],y,s=30,alpha=.3,color=BLUE,edgecolors='none')
    ax.plot([0,89],[0,89],'--',color=ORANGE,lw=1.5,label='Perfect prediction')
    ax.axvline(40,color='#999',lw=.8)
    ax.set(xlim=(-2,92),ylim=(-2,92),xlabel='Predicted hours',ylabel='Observed hours last week')
    ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.12)
    ax.legend(loc='upper left',fontsize=9)
    fig.tight_layout();save(fig,'01_poster_linear_predictions')

                                                                              
    scenarios=pd.DataFrame([dict(autonomy=a,job_satisfaction=s,age=age_mean,
                     education_years=float(train.education_years.mean()))
                           for s in range(1,5) for a in range(1,5)])
    S=features(scenarios,age_mean).to_numpy()
    estimates=[]
    for k,row in scenarios.iterrows():
        est,lo,hi,se=contrast(S[k],b,cov,df)
        n=int(((train.autonomy==row.autonomy)&(train.job_satisfaction==row.job_satisfaction)).sum())
        estimates.append(dict(autonomy=int(row.autonomy),satisfaction=int(row.job_satisfaction),
                              n=n,adjusted_hours=est,CI_low=lo,CI_high=hi))
    cells=pd.DataFrame(estimates);cells.to_csv(TAB/'adjusted_cell_means.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(10.6,8.2),sharex=True,sharey=True)
    for s,ax in enumerate(axes.flat,1):
        sub=train[train.job_satisfaction.eq(s)]
        ax.scatter(sub.autonomy+RNG.uniform(-.24,.24,len(sub)),sub.hours_last_week,
                   s=13,alpha=.19,color='#69777e',edgecolors='none')
        g=cells[cells.satisfaction.eq(s)]
        ax.errorbar(g.autonomy,g.adjusted_hours,
             yerr=[g.adjusted_hours-g.CI_low,g.CI_high-g.adjusted_hours],
             fmt='o-',color=BLUE,lw=1.6,capsize=4,ms=6)
        ax.set_title(SAT[s],loc='left',fontsize=14)
        for _,r in g.iterrows(): ax.text(r.autonomy,94,f'n={int(r.n)}',ha='center',fontsize=12)
        ax.set(xlim=(.5,4.5),ylim=(-4,101),xticks=[1,2,3,4])
        ax.set_xticklabels(['Most\n1','2','3','Least\n4'])
        ax.grid(axis='y',alpha=.15)
    axes[0,0].set_ylabel('Hours last week');axes[1,0].set_ylabel('Hours last week')
    axes[1,0].set_xlabel('Autonomy code'); axes[1,1].set_xlabel('Autonomy code')
    fig.text(.5,.025,'Gray: raw training workers. Blue: adjusted means and 95% HC3 intervals.\nAge and education held at training means; n = training cell size. Intervals are for means, not individuals.',
             ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.085,1,1]);save(fig,'02_interaction_individuals')
    cr=[]
    for s in range(1,5):
        v=S[(s-1)*4+3]-S[(s-1)*4]
        est,lo,hi,se=contrast(v,b,cov,df)
        cr.append(dict(satisfaction=s,label=SAT[s],contrast_hours=est,CI_low=lo,CI_high=hi,
                       n_most=int(cells.loc[(cells.satisfaction==s)&(cells.autonomy==1),'n'].iloc[0]),
                       n_least=int(cells.loc[(cells.satisfaction==s)&(cells.autonomy==4),'n'].iloc[0])))
    contrasts=pd.DataFrame(cr);contrasts.to_csv(TAB/'autonomy_contrasts.csv',index=False)
    v=(S[15]-S[12])-(S[3]-S[0])
    did=contrast(v,b,cov,df)
                                                                                 
    ints=[i for i,c in enumerate(X.columns) if c in [f'a{a}_s{s}' for a in [2,3,4] for s in [2,3,4]]]
    assert len(ints)==9
    bc=b[ints]; cc=cov[np.ix_(ints,ints)]
    wald=float(bc@np.linalg.solve(cc,bc)/len(ints))
    joint_p=float(f.sf(wald,len(ints),df))
    fig,ax=plt.subplots(figsize=(8.6,4.2))
    yy=np.arange(4)
    ax.errorbar(contrasts.contrast_hours,yy,
        xerr=[contrasts.contrast_hours-contrasts.CI_low,contrasts.CI_high-contrasts.contrast_hours],
        fmt='o',capsize=4,color=BLUE,lw=2)
    labels=[f'{r.label}\nmost n={r.n_most}, least n={r.n_least}' for r in contrasts.itertuples()]
    ax.set_yticks(yy,labels,fontsize=12);ax.invert_yaxis();ax.axvline(0,color='#999',ls='--')
    ax.set_xlabel('Adjusted hours: least minus most autonomy (95% HC3 CI)')
    ax.grid(axis='x',alpha=.15)
    fig.tight_layout();save(fig,'03_autonomy_contrasts')
    coefs=pd.DataFrame({'term':X.columns,'estimate':b,'HC3_SE':np.sqrt(np.diag(cov))})
    coefs['CI_low']=coefs.estimate-t.ppf(.975,df)*coefs.HC3_SE
    coefs['CI_high']=coefs.estimate+t.ppf(.975,df)*coefs.HC3_SE
    coefs.to_csv(TAB/'regression_coefficients_HC3.csv',index=False)
                                                                                   
                                                                                   
    C=features(train,age_mean,collapsed=True)
    cb,cv,cdf=fit_hc3(C,train.hours_last_week)
    vv=np.zeros(C.shape[1]); vv[list(C.columns).index('interaction')]=1
    collapsed=contrast(vv,cb,cv,cdf)
    sensitivity=train.assign(autonomy_group=np.where(train.autonomy.le(2),'Endorses freedom','Does not endorse'),
                             satisfaction_group=np.where(train.job_satisfaction.le(2),'Satisfied','Dissatisfied'))
    sensitivity.groupby(['autonomy_group','satisfaction_group']).agg(n=('hours_last_week','size'),
                       mean_hours=('hours_last_week','mean')).to_csv(TAB/'collapsed_group_sizes.csv')

                                                                                  
    regional=[]
    base=baseline.set_index(['year','id'],drop=False)
    assert base.index.is_unique
    for region,label in REGIONS.items():
        group=d[d.region.eq(region)]
        ids=pd.MultiIndex.from_frame(group[['year','respondent_id']])
        domain=base.loc[ids]
        mean,lo,hi=survey_mean(base,domain,'hrs1')
        gpred=pred[pred.region.eq(region)]
        err=(gpred['Linear regression']-gpred.hours_last_week).to_numpy()
        boot=RNG.choice(err,size=(4000,len(err)),replace=True).mean(axis=1)
        regional.append(dict(region=region,label=label,n=len(group),test_n=len(gpred),
            weighted_mean_hours=mean,CI_low=lo,CI_high=hi,
            test_bias=float(err.mean()),bias_low=np.quantile(boot,.025),bias_high=np.quantile(boot,.975)))
    regions=pd.DataFrame(regional);regions.to_csv(TAB/'regional_analysis.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    yy=np.arange(4)
    axes[0].errorbar(regions.weighted_mean_hours,yy,
        xerr=[regions.weighted_mean_hours-regions.CI_low,regions.CI_high-regions.weighted_mean_hours],
        fmt='o',color=BLUE,capsize=4)
    axes[0].set_yticks(yy,[f'{r.label}\nn={r.n}, test n={r.test_n}' for r in regions.itertuples()])
    axes[0].set_xlabel('Weighted mean hours (95% design CI)')
    axes[0].set_title('Work hours across regions',fontsize=13)
    axes[1].errorbar(regions.test_bias,yy,
        xerr=[regions.test_bias-regions.bias_low,regions.bias_high-regions.test_bias],
        fmt='o',color=ORANGE,capsize=4)
    axes[1].axvline(0,color='#999',ls='--');axes[1].set_xlabel('Predicted minus observed hours\n(95% test bootstrap CI)')
    axes[1].set_title('Linear-model regional errors',fontsize=13)
    axes[0].invert_yaxis()
    for ax in axes:ax.grid(axis='x',alpha=.15)
    fig.text(.5,.01,'Means: WTSSNRPS / VSTRAT / VPSU, complete-case domains. Error CIs: unweighted, fixed fitted model.\nRegion is broad interview geography; these are descriptive comparisons, not regional causal effects.',ha='center',fontsize=8.5)
    fig.tight_layout(rect=[0,.1,1,1]);save(fig,'04_regional_analysis')

    fig,ax=plt.subplots(figsize=(7.7,3.2))
    ax.errorbar(diffs.RMSE_change,np.arange(3),
        xerr=[diffs.RMSE_change-diffs.CI_low,diffs.CI_high-diffs.RMSE_change],
        fmt='o',color=BLUE,capsize=5,lw=2)
    ax.set_yticks(range(3),MODELS);ax.invert_yaxis();ax.axvline(0,color=ORANGE,ls='--')
    ax.set_xlabel('RMSE change versus mean baseline (hours)\nNegative = improvement; 95% paired test bootstrap CI')
    ax.grid(axis='x',alpha=.15);fig.tight_layout();save(fig,'05_model_comparison')

                                                                                    
    errors=[]
    for name in MODELS:
        pp=pred[name].to_numpy()
        for label,mask in [('Below 30',y<30),('30 to 50',(y>=30)&(y<=50)),('Above 50',y>50)]:
            errors.append(dict(Model=name,observed_hours_group=label,n=int(mask.sum()),
                          bias=float((pp[mask]-y[mask]).mean()),MAE=float(abs(pp[mask]-y[mask]).mean())))
    pd.DataFrame(errors).to_csv(TAB/'errors_by_observed_hours.csv',index=False)
    largest=pred.copy();largest['linear_error']=largest['Linear regression']-largest.hours_last_week
    largest['absolute_error']=largest.linear_error.abs()
    fig,ax=plt.subplots(figsize=(8,4))
    ax.scatter(y, pred['Linear regression']-y,alpha=.3,s=23,color=BLUE,edgecolors='none')
    ax.axhline(0,color=ORANGE,ls='--')
    ax.set(xlabel='Observed hours last week',ylabel='Predicted minus observed hours',
           title='Short workweeks overpredicted; long ones underpredicted')
    ax.text(.02,.03,'Grouping by the outcome mechanically relates outcome and residual;\nuse this to describe errors, not to infer a causal mechanism.',transform=ax.transAxes,fontsize=8)
    fig.tight_layout();save(fig,'06_individual_errors')

                                                                       
    cols=['hours_last_week','autonomy','job_satisfaction','age','education_years']
    names=['Hours last week','Autonomy (1=most)','Satisfaction (1=most)','Age','Education years']
    d[cols].corr(method='pearson').to_csv(TAB/'pearson_correlations.csv')
    d[cols].corr(method='spearman').to_csv(TAB/'spearman_correlations.csv')
    fig,ax=plt.subplots(figsize=(17,7))
    plot_tree(tree,feature_names=pcols,filled=True,rounded=True,impurity=False,precision=1,fontsize=9,ax=ax)
    ax.set_title('Decision tree: depth 3, minimum leaf n=30')
    fig.tight_layout();save(fig,'decision_tree')
    summary={'audit':audit,'training_n':len(train),'test_n':len(pred),
        'interaction_extreme_difference_in_differences':dict(zip(['estimate','CI_low','CI_high','SE'],did)),
        'interaction_joint_HC3_Wald_F':wald,'interaction_joint_df':len(ints),'interaction_joint_p':joint_p,
        'collapsed_interaction':dict(zip(['estimate','CI_low','CI_high','SE'],collapsed)),
        'training_mean_hours':float(train.hours_last_week.mean()),
        'predicted_ranges':{name:[float(pred[name].min()),float(pred[name].max())] for name in MODELS},
        'observed_test_range':[float(y.min()),float(y.max())],
        'assumptions':'Training HC3 CIs are unweighted and not survey-design adjusted. Test bootstrap holds fits fixed. Regional means use survey-design domain linearization.',
        'verification':'Models fit from the included GSS extract with reproducible split seed 340.'}
    (ROOT/'results'/'analysis_summary.json').write_text(json.dumps(summary,indent=2))
    print(metrics.round(4).to_string(index=False))
    print(diffs.round(4).to_string(index=False))
    print(contrasts.round(3).to_string(index=False))
    print(regions.round(3).to_string(index=False))
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
