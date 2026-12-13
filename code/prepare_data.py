"""Prepare the analytic sample from the minimal public GSS 2022 extract."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data';OUT=ROOT/'results'

def prepare():
    (OUT/'tables').mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(DATA/'gss_2022.csv')
    baseline=raw.loc[raw.wtssnrps.notna() & raw.wtssnrps.gt(0)].copy()
    employed=baseline.loc[baseline.wrkstat.isin([1,2])].copy()
    valid=employed.copy()
    ranges={'hrs1':(0,89),'wkfreedm':(1,4),'satjob':(1,4),'age':(18,89),'educ':(0,20)}
    for c,(lo,hi) in ranges.items():valid.loc[~valid[c].between(lo,hi),c]=float('nan')
    d=valid.dropna(subset=list(ranges)).rename(columns={'id':'respondent_id','hrs1':'hours_last_week','wkfreedm':'autonomy','satjob':'job_satisfaction','educ':'education_years'}).reset_index(drop=True)
    assert d.region.isin([1,2,3,4]).all()
    assert d.region.eq(d.region_7222.map({1:1,2:1,3:2,4:2,5:3,6:3,7:3,8:4,9:4})).all()
    _,test_ix=train_test_split(np.arange(len(d)),test_size=.2,random_state=340)
    d['split']='train';d.loc[test_ix,'split']='test'
    d.to_csv(DATA/'analysis_2022.csv',index=False)
    d[['hours_last_week','autonomy','job_satisfaction','age','education_years']].to_csv(DATA/'showmydata_input.csv',index=False)
    audit={'raw_n':len(raw),'baseline_n':len(baseline),'employed_n':len(employed),'complete_n':len(d),'excluded_core_n':len(employed)-len(d),'zero_hours_n':int(d.hours_last_week.eq(0).sum()),'topcoded_hours_n':int(d.hours_last_week.eq(89).sum()),'source_url':'https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/2022_stata.zip','source_extract_sha256':hashlib.sha256((DATA/'gss_2022.csv').read_bytes()).hexdigest()}
    (OUT/'data_audit.json').write_text(json.dumps(audit,indent=2))
    return d,baseline,audit

def download_source_extract():
    """Optionally reacquire these columns from the original public release."""
    import tempfile, urllib.request, zipfile
    columns=['year','id','wrkstat','hrs1','wkfreedm','satjob','age','educ','wtssnrps','vstrat','vpsu','region','region_7222']
    url='https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/2022_stata.zip'
    DATA.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        archive=Path(directory)/'source.zip'
        urllib.request.urlretrieve(url,archive)
        with zipfile.ZipFile(archive) as z:
            name=next(n for n in z.namelist() if n.lower().endswith('gss2022.dta'))
            with z.open(name) as f:
                pd.read_stata(f,convert_categoricals=False,columns=columns).to_csv(DATA/'gss_2022.csv',index=False)

if __name__=='__main__':
    import sys
    if '--download' in sys.argv:download_source_extract()
    print(json.dumps(prepare()[2],indent=2))
