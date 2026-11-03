"""Separate conditional-response compatibility from marginal input similarity."""
import copy
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from prepare_source_relevance import DEST as MARGINAL, BASE, OUT, trajectory, round_robin

DEST=OUT/'conditional_source_v1'


class JointDomainModel(nn.Module):
    def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(25,16),nn.GELU(),nn.Linear(16,1))
    def forward(self,x):return self.net(x).squeeze(-1)


def main():
    torch.set_num_threads(2);DEST.mkdir(exist_ok=True);(DEST/'selector_models').mkdir(exist_ok=True)
    raw=np.load(BASE/'dataset.npz');old=np.load(MARGINAL/'selection.npz');mf=pd.read_csv(BASE/'manifest.csv')
    sx=trajectory(raw['source_train_x']);tx=trajectory(raw['target_train_x']);sy=raw['source_train_y'];ty=raw['target_train_y']
    sf=old['source_folds'];tf=old['target_folds'];days=mf[mf.group.eq('source_train')].sort_values('array_row').day.to_numpy()
    paths=[BASE/'dataset.npz',BASE/'manifest.csv',MARGINAL/'selection.npz'];hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    config=dict(source_budget=1000,target_response_labels=100,
        mechanism='Balanced domain logit for joint(history,response) minus marginal-history domain logit estimates conditional-response log-density ratio. Rank sources within day using this score.',
        controls='Same source day quotas and1000source windows; marginal relevance; random; full source; conditional score with target training responses permuted within training-day folds',
        label_boundary='Only source pretraining responses and original100target training responses. No target validation/evaluation inputs or responses in selectors.',
        classifier='25->16 GELU->1; same optimizer,loss and early stop as marginal discriminator; source-held-day scoring',
        limitation='Estimated domain logits need not be calibrated density ratios; covariate support and conditional estimates uncertain with100examples')
    (DEST/'selection_protocol.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    rng=np.random.default_rng(20261104);permutation=np.arange(len(ty))
    for fold in range(3):
        ix=np.flatnonzero(tf==fold);permutation[ix]=rng.permutation(ix)
    arrays=dict(target_permutation=permutation);records=[];logs=[]
    for kind in ['conditional','permuted_target_response']:
        target_y=ty if kind=='conditional' else ty[permutation]
        s=np.c_[sx,sy].astype(np.float32);t=np.c_[tx,target_y].astype(np.float32);joint_scores=np.zeros(len(s))
        for fold in range(3):
            fit_s=sf!=fold;fit_t=tf!=fold;hold_s=~fit_s;hold_t=~fit_t
            pool=np.r_[s[fit_s],t[fit_t]];mean=pool.mean(0);std=np.maximum(pool.std(0),.05)
            a=torch.tensor((s-mean)/std);b=torch.tensor((t-mean)/std)
            torch.manual_seed(20261031+fold);model=JointDomainModel();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001);loss=nn.BCEWithLogitsLoss();best=float('inf');saved=None;stale=0
            for epoch in range(1,101):
                model.train();objective=(loss(model(a[fit_s]),torch.zeros(int(fit_s.sum())))+loss(model(b[fit_t]),torch.ones(int(fit_t.sum()))))/2
                opt.zero_grad();objective.backward();opt.step();model.eval()
                with torch.no_grad():vl=float((loss(model(a[hold_s]),torch.zeros(int(hold_s.sum())))+loss(model(b[hold_t]),torch.ones(int(hold_t.sum()))))/2)
                logs.append(dict(kind=kind,fold=fold,epoch=epoch,train_loss=float(objective.detach()),validation_loss=vl))
                if vl<best-1e-6:best=vl;saved=copy.deepcopy(model.state_dict());stale=0
                else:stale+=1
                if stale>=10:break
            model.load_state_dict(saved);model.eval()
            with torch.no_grad():joint_scores[hold_s]=model(a[hold_s]).numpy()
            torch.save(dict(state_dict=saved,mean=torch.tensor(mean),std=torch.tensor(std),kind=kind,fold=fold),DEST/'selector_models'/f'{kind}_{fold}.pt')
        conditional_score=joint_scores-old['relevance'];selected=round_robin(days,conditional_score,1000)
        arrays[kind+'_joint']=joint_scores;arrays[kind+'_score']=conditional_score;arrays[kind+'_indices']=selected
        for i in selected:records.append(dict(kind=kind,array_row=int(i),day=days[i],score=float(conditional_score[i])))
    np.savez_compressed(DEST/'selection.npz',**arrays);pd.DataFrame(records).to_csv(DEST/'selected_source_manifest.csv',index=False);pd.DataFrame(logs).to_csv(DEST/'selector_logs.csv',index=False)
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    (DEST/'selection_complete.json').write_text(json.dumps(dict(input_hashes=hashes,auxiliary_selector_fits=6,target_training_responses_used=100,heldout_target_responses_used=0),indent=2),encoding='utf-8')
    print(pd.DataFrame(records).groupby('kind').agg(windows=('array_row','size'),days=('day','nunique'),mean_score=('score','mean')).to_string(),flush=True)


if __name__=='__main__':main()
