"""Audit verified TUM files or repeat the experiment from the bundled subset."""
from acquire import base, cols
import hashlib, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

cache = base/'seconds.parquet'
if len(sys.argv)>1:
    audit, frames = [], []
    for line in (base/'checksum.sha512').read_text().splitlines():
        digest, name = line.split()
        path = Path(sys.argv[1])/name.split(chr(92))[-1]
        if not path.exists() or hashlib.sha512(path.read_bytes()).hexdigest()!=digest:
            continue
        d = pd.read_csv(path,usecols=cols)[cols]
        audit.append([path.name,len(d),*d.count(),len(d.dropna())])
        d.index = pd.to_timedelta(d.pop('time'),unit='s')
        for c,(lo,hi) in zip(cols[1:],[(0,400),(100,1100),(-2000,2000),(-50,100)]):
            d[c] = d[c].where(d[c].between(lo,hi))
        s = d.resample('1s').mean().ffill(limit=2)
        if len(s.dropna(subset=cols[1:4]))>=120:
            frames.append(s.assign(trip=path.stem))
    pd.DataFrame(audit,columns=['file','rows',*cols,'complete_rows']).to_csv(base/'verified.csv',index=False)
    pd.concat(frames).to_parquet(cache)

data = pd.read_parquet(cache)
rows, splits = [], {}
for tid, d in data.groupby('trip'):
    speed = d.vehicle_speed
    p = d.hv_voltage*d.hv_current/1000
    x = pd.DataFrame(dict(speed=speed,avg=speed.rolling(10).mean(),now=p,future=p.shift(-30))).dropna()
    if len(x)>=60:
        rows.append(x.assign(trip=tid))
df = pd.concat(rows)
ids = sorted(df.trip.unique())
print('Eligible',len(ids),len(df))
scores = []
for seed in [42,1,2] if len(ids)>=5 else range(len(ids)):
    a = np.random.default_rng(seed).permutation(ids)
    k = max(1, round(.15*len(a)))
    groups = dict(train=a[2*k:].tolist(),validation=a[k:2*k].tolist(),test=a[:k].tolist())
    if len(ids)<5:
        groups = dict(train=ids[:seed]+ids[seed+1:],validation=[],test=[ids[seed]])
    splits[seed] = groups
    train,val,test = [df[df.trip.isin(g)] for g in groups.values()]
    features = ['speed','avg']
    model = lgb.LGBMRegressor(n_estimators=300,learning_rate=.03,n_jobs=2,verbosity=-1,random_state=seed)
    if val.empty:
        model.set_params(n_estimators=100)
        model.fit(train[features],train.future-train.now)
    else:
        model.fit(train[features],train.future-train.now,eval_set=[(val[features],val.future-val.now)],eval_metric='rmse',callbacks=[lgb.early_stopping(30,verbose=False)])
    model.booster_.save_model(str(base/f'power_{seed}.txt'))
    for label,pred in [('Persistence',test.now),('Training mean',train.future.mean()),('LightGBM',test.now+model.predict(test[features]))]:
        err = test.future-pred
        scores.append([seed,label,len(test),err.abs().mean(),np.sqrt((err**2).mean())])
(base/'splits.json').write_text(json.dumps(splits,indent=2))
out = pd.DataFrame(scores,columns=['seed','model','seconds','MAE','RMSE'])
out.to_csv(base/'scores.csv',index=False)
print(out.groupby('model')[['MAE','RMSE']].mean())
