"""Reproduce stored-prediction age checks and nominal diagnostic agreement on CPU."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parents[1]
def metrics(y,p):
    pred=p>.5;tp=int(((y==1)&pred).sum());fn=int(((y==1)&~pred).sum());tn=int(((y==0)&~pred).sum());fp=int(((y==0)&pred).sum())
    se=tp/(tp+fn);sp=tn/(tn+fp)
    return dict(n=len(y),normal=int((y==0).sum()),CHD=int((y==1).sum()),balanced_accuracy=(se+sp)/2,
        macro_f1=.5*(2*tp/(2*tp+fp+fn)+2*tn/(2*tn+fp+fn)),sensitivity=se,specificity=sp,confusion_matrix=[[tn,fp],[fn,tp]])
def correlation(age,score,seed):
    x=rankdata(age).astype(float);z=rankdata(score).astype(float);x-=x.mean();z-=z.mean();scale=np.linalg.norm(x)*np.linalg.norm(z)
    observed=float(x@z/scale);rng=np.random.default_rng(seed);extreme=0
    for _ in range(10000):extreme+=abs(rng.permutation(x)@z/scale)>=abs(observed)-1e-14
    return dict(n=len(x),rho=observed,permutation_p=(extreme+1)/10001)
def kappa(cm):
    n=int(cm.sum());agree=int(np.trace(cm));po=agree/n;pe=float(cm.sum(0)@cm.sum(1)/n**2)
    return dict(n=n,agree=agree,disagree=n-agree,observed_agreement=po,expected_chance_agreement=pe,unweighted_cohen_kappa=(po-pe)/(1-pe))
def main():
    with (ROOT/'analysis_inputs/perceiver_test_age.csv').open(newline='') as f:rows=sorted(csv.DictReader(f),key=lambda r:r['case_id'])
    assert len(rows)==154
    y=np.array([int(r['label']) for r in rows]);days=np.array([int(r['gestational_days']) for r in rows]);p=np.array([float(r['prob_abnormal']) for r in rows])
    normal=np.flatnonzero(y==0);chd=np.flatnonzero(y==1)
    distance=abs(days[chd,None]-days[normal][None,:]);rng=np.random.default_rng(20261023)
    cost=np.where(distance<=7,distance+rng.uniform(0,1e-6,distance.shape),100000.)
    ri,ci=linear_sum_assignment(np.concatenate([cost,np.full((len(chd),len(chd)),1000.)],axis=1))
    pairs=[(int(chd[i]),int(normal[j])) for i,j in zip(ri,ci) if j<len(normal) and distance[i,j]<=7]
    mc=np.array([a for a,b in pairs]);mn=np.array([b for a,b in pairs]);matched=np.r_[mc,mn]
    rng=np.random.default_rng(20261023);draws=[rng.choice(normal,len(pairs),replace=False) for _ in range(2000)]
    ref=[metrics(y[np.r_[mc,draw]],p[np.r_[mc,draw]]) for draw in draws]
    model=dict(linked_test=metrics(y,p),age_matched=metrics(y[matched],p[matched]),
        class_balanced_reference={key:dict(median=float(np.median([r[key] for r in ref])),p025=float(np.quantile([r[key] for r in ref],.025)),p975=float(np.quantile([r[key] for r in ref],.975))) for key in ['balanced_accuracy','macro_f1']},
        within_normal=correlation(days[normal],p[normal],20261023),within_CHD=correlation(days[chd],p[chd],20261024))
    with (ROOT/'analysis_inputs/diagnostic_contingency_matrix.csv').open(newline='') as f:
        matrix=np.array([[int(v) for v in row[1:]] for row in list(csv.reader(f))[1:]],dtype=np.int64)
    binary=np.array([[matrix[0,0],matrix[0,1:].sum()],[matrix[1:,0].sum(),matrix[1:,1:].sum()]])
    diagnostic={name:kappa(cm) for name,cm in [('diagnostic_13_categories',matrix),('within_133_CHD',matrix[1:,1:]),('normal_vs_CHD',binary)]}
    expected=json.loads((ROOT/'reported_results/analysis_results.json').read_text())
    def compare(a,b):
        if isinstance(a,dict):
            for key,value in a.items():compare(value,b[key])
        elif isinstance(a,list):assert a==b
        else:assert abs(float(a)-float(b))<1e-12,(a,b)
    compare(model,expected['Perceiver']);compare(diagnostic,expected['diagnostic_agreement'])
    assert len(pairs)==expected['gestational_age']['after_matching']['pairs']==28
    result=dict(passed=True,training_or_model_inference_performed=False,matched_pairs=len(pairs),Perceiver=model,diagnostic_agreement=diagnostic)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
