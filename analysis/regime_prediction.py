"""Frozen retrospective regime-head experiment: prepare, train, verify/report.

Run each phase separately. No historical inputs or checkpoints are overwritten.
"""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from train_response_transfer import ResponseModel, seed_all

OUT = Path(__file__).resolve().parent / 'outputs'
DEST = OUT / 'regime_prediction_v1'
DIRECTIONS = ['TBM10_to_TBM9', 'TBM9_to_TBM10']
GROUPS = ['source_train', 'source_validation', 'target_train', 'target_validation', 'target_evaluation']
MODES = ['base', 'bias', 'regime', 'random', 'uniform']
SEEDS = list(range(42, 47))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')


def load_data(direction):
    p = OUT / 'power_transport_v1' / direction
    return dict(np.load(p / 'dataset.npz')), json.loads((p / 'data_config.json').read_text()), pd.read_csv(p / 'manifest.csv')


class RegimeModel(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.core = ResponseModel()
        self.mode = mode
        if mode in ['regime', 'random']:
            self.correction = nn.Linear(24, 4)
            nn.init.zeros_(self.correction.weight)
            nn.init.zeros_(self.correction.bias)
        elif mode == 'bias':
            self.bias = nn.Parameter(torch.zeros(4))
        elif mode == 'uniform':
            self.projection = nn.Linear(24, 4, bias=False)
            self.readout = nn.Parameter(torch.zeros(4))

    def forward(self, x, r):
        h = self.core.gru(x)[1][-1]
        z = self.core.head(h).squeeze(-1)
        if self.mode in ['regime', 'random']:
            z = z + self.correction(h).gather(1, r[:, None]).squeeze(1)
        elif self.mode == 'bias':
            z = z + self.bias[r]
        elif self.mode == 'uniform':
            z = z + (torch.tanh(self.projection(h)) * self.readout).sum(1)
        return z


def prepare():
    DEST.mkdir(exist_ok=True)
    if (DEST / 'protocol.json').exists():
        raise RuntimeError('Protocol exists; do not overwrite a frozen run.')
    protocol = dict(date='2026-11-02', retrospective=True, independent_test=False,
        hypothesis='Historical F/n and T change groups help a shared GRU predict 20..25s torque.',
        directions=DIRECTIONS, seeds=SEEDS, modes=MODES,
        budgets=dict(source_train=5000, source_validation=800, target_train=100, target_validation=1000, target_evaluation=3000),
        input='Unchanged existing power_transport_v1 bidirectional queues; four observations, six signals plus past relative time; future zeros retained.',
        grouping='In original standardized log1p input coordinates: current minus mean past3, divided by source-training observation IQR. IQR <=1e-8 replaced by1. max(abs F,abs n), abs T. Source-training score75pct, strict >, r=2*Fn_high+T_high (R1,R3,R2,R4).',
        random_control='Within each direction/split fixed-seed permutation of true group IDs, exact same frequencies, no label values used. Stored lookup for replay only; a negative control, not an online grouping method.',
        capacity_control='100 parameters: 24->4 bias-free projection, tanh, four output weights initialized zero; all trainable, no regime input.',
        initialization='Same seed/core initialization in all modes; every added correction initially exactly zero.',
        source_fit='SmoothL1 on standardized log delta; AdamW lr.001 wd.0001 batch128 max60 patience10 clip1; source-validation same loss selects; reset paired RNG at fit start.',
        target_fit='Raw torque MAE / fixed target-training mean; AdamW lr.0005 wd.0001 batch16 max100 patience15 clip1; raw validationMAE selects, epoch0 eligible; paired RNG reset.',
        comparisons='Every source architecture evaluated frozen and after ordinary full target adaptation; base target-only plus persistence. New modes are pretrained on same source5000 before target100 adaptation.',
        source_reuse='Reuse 10 existing base source checkpoints (5 original forward,5 power_transport reverse); same source inputs/loss/budget. Four augmented source modes trained anew.',
        planned_new_neural_fits=100, reused_source_checkpoints=10,
        primary='Five-seed mean overall raw MAE. Candidate must improve versus plain_finetune, source_frozen, bias, random and uniform in both validation and development, separately in both directions; >0 gain required, magnitudes/day intervals/month stability reported. This operationalizes a conservative all-direction gate, not a significance/all-seed rule.',
        secondary='All four groups, especially R2/R3/R4; monthly/day-block paired descriptive intervals; no outcome-based filtering.',
        failure='If primary gate fails, close this candidate; no threshold/head/loss tuning or additional search on current development.',
        limits='Existing exposed data only; no physical causal, geology, independent-site or100-total-label claim; no new500/1000budget runs.')
    write(DEST / 'protocol.json', protocol)
    hashes = {}; coverage = []; checks = []
    for direction in DIRECTIONS:
        a, cfg, mf = load_data(direction)
        folder = DEST / direction
        folder.mkdir(exist_ok=True)
        base = OUT / 'power_transport_v1' / direction
        for name in ['dataset.npz', 'data_config.json', 'manifest.csv']:
            hashes[str(base / name)] = sha(base / name)
        sx = a['source_train_x'][:, :, :6].astype(float)
        iqr = np.diff(np.quantile(sx.reshape(-1, 6), [.25, .75], axis=0), axis=0)[0]
        scale = np.where(iqr > 1e-8, iqr, 1.)
        def scores(x):
            delta = np.abs(x[:, -1, :6] - x[:, :3, :6].mean(1)) / scale
            return np.column_stack([delta[:, [0, 2]].max(1), delta[:, 1]])
        threshold = np.quantile(scores(sx), .75, axis=0)
        ids = {}
        for gi, g in enumerate(GROUPS):
            score = scores(a[g + '_x'].astype(float))
            r = ((score[:, 0] > threshold[0]).astype(int) * 2 + (score[:, 1] > threshold[1]).astype(int))
            ids[g] = r
            ids[g + '_random'] = np.random.default_rng(20261102 + gi).permutation(r)
            assert np.array_equal(np.bincount(r, minlength=4), np.bincount(ids[g+'_random'], minlength=4))
            m = mf[mf.group.eq(g)].sort_values('array_row').reset_index(drop=True)
            assert len(m) == len(r) == protocol['budgets'][g]
            assert np.array_equal(m.array_row.to_numpy(), np.arange(len(m)))
            # Independently decode stored labels; no changes to existing arrays.
            decoded = np.expm1(a[g+'_current_log_T'] + a[g+'_y']*cfg['label_delta_std'] + cfg['label_delta_mean'])
            assert np.allclose(decoded, a[g+'_truth'], atol=.05, rtol=1e-5)
            for k, label in enumerate(['R1', 'R3', 'R2', 'R4']):
                sub = m.iloc[np.flatnonzero(r == k)]
                coverage.append(dict(direction=direction, group=g, regime=label, n=len(sub), days=sub.day.nunique(), months=pd.to_datetime(sub.query_time).dt.to_period('M').nunique()))
            hs = pd.to_datetime(m.history_start); lt = pd.to_datetime(m.label_time)
            assert (hs.iloc[1:].to_numpy() > lt.iloc[:-1].to_numpy()).all()
            x = a[g+'_x']; assert np.isfinite(x).all() and (x[:,-1,6] == 0).all()
            assert (np.diff(x[:,:,6], axis=1) > 0).all() and (np.diff(x[:,:,6], axis=1) <= 1.00001).all()
        assert pd.to_datetime(mf[mf.group.eq('source_validation')].label_time).max() < pd.to_datetime(mf[mf.group.eq('target_validation')].history_start).min()
        np.savez_compressed(folder / 'groups.npz', **ids)
        write(folder / 'group_config.json', dict(space='standardized log1p history', source_IQR=iqr.tolist(), scale=scale.tolist(), thresholds=threshold.tolist(), mapping={'0':'R1','1':'R3','2':'R2','3':'R4'}))
        for mode, count in [('base',3209),('bias',3213),('regime',3309),('random',3309),('uniform',3309)]:
            seed_all(42); model = RegimeModel(mode)
            x = torch.tensor(a['target_train_x'][:16]); r = torch.tensor(ids['target_train'][:16])
            assert sum(p.numel() for p in model.parameters()) == count
            with torch.no_grad(): assert torch.equal(model(x,r), model.core(x))
            checks.append(dict(direction=direction, mode=mode, parameters=count, zero_identity=True))
        hashes[str(folder / 'groups.npz')] = sha(folder / 'groups.npz')
        hashes[str(folder / 'group_config.json')] = sha(folder / 'group_config.json')
        for seed in SEEDS:
            path = source_path(direction, seed)
            hashes[str(path)] = sha(path)
    pd.DataFrame(coverage).to_csv(DEST / 'coverage.csv', index=False)
    write(DEST / 'preparation.json', dict(status='passed', input_hashes=hashes, structure_checks=checks, protocol_hash=sha(DEST/'protocol.json')))
    print(pd.DataFrame(coverage).to_string(index=False), flush=True)


def source_path(direction, seed):
    if direction == DIRECTIONS[0]: return OUT/'response_transfer_v1/models'/f'pretrain_full_{seed}.pt'
    return OUT/'power_transport_v1'/direction/'models'/f'source_{seed}.pt'


def infer(model, x, r):
    model.eval()
    with torch.no_grad(): return torch.cat([model(x[i:i+512], r[i:i+512]) for i in range(0,len(x),512)])


def decode(z, current, cfg):
    return torch.expm1(torch.clamp(current + z*cfg['label_delta_std'] + cfg['label_delta_mean'], -20,20)).clamp(min=0)


def fit_model(model, data, groups, cfg, stage, seed):
    seed_all(seed)
    sg, vg = ('source_train','source_validation') if stage == 'source' else ('target_train','target_validation')
    source = stage == 'source'
    opt = torch.optim.AdamW(model.parameters(), lr=.001 if source else .0005, weight_decay=.0001)
    def loss(z, g):
        if source: return nn.functional.smooth_l1_loss(z, data[g+'_y'])
        return abs(decode(z,data[g+'_current_log_T'],cfg)-data[g+'_truth']).mean()
    initial = float(loss(infer(model,data[vg+'_x'],groups[vg]),vg))
    best = float('inf') if source else initial
    state = copy.deepcopy(model.state_dict()); ep = 0; stale = 0; log = []
    for epoch in range(1,61 if source else 101):
        model.train(); order=np.random.permutation(len(data[sg+'_x'])); total=0.
        for start in range(0,len(order),128 if source else 16):
            ix=order[start:start+(128 if source else 16)]
            z=model(data[sg+'_x'][ix],groups[sg][ix])
            if source: l=nn.functional.smooth_l1_loss(z,data[sg+'_y'][ix])
            else: l=abs(decode(z,data[sg+'_current_log_T'][ix],cfg)-data[sg+'_truth'][ix]).mean()/data[sg+'_truth'].mean().clamp(min=1)
            assert torch.isfinite(l)
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(model.parameters(),1); opt.step(); total+=float(l.detach())*len(ix)
        val=float(loss(infer(model,data[vg+'_x'],groups[vg]),vg))
        log.append(dict(epoch=epoch, train_loss=total/len(order), validation_objective=val))
        if val < best-1e-6: best=val; state=copy.deepcopy(model.state_dict()); ep=epoch; stale=0
        else: stale+=1
        if stale >= (10 if source else 15): break
    model.load_state_dict(state)
    return log, ep, initial


def train():
    prep=json.loads((DEST/'preparation.json').read_text(encoding='utf-8'))
    assert sha(DEST/'protocol.json') == prep['protocol_hash']
    assert all(sha(p)==h for p,h in prep['input_hashes'].items())
    started=time.perf_counter()
    for direction in DIRECTIONS:
        a,cfg,mf=load_data(direction); folder=DEST/direction
        data={k:torch.tensor(v,dtype=torch.float32) for k,v in a.items()}
        ids=dict(np.load(folder/'groups.npz'))
        for sub in ['models','logs','predictions']: (folder/sub).mkdir(exist_ok=True)
        for seed in SEEDS:
            for mode in MODES:
                seed_all(seed); model=RegimeModel(mode)
                groups={g:torch.tensor(ids[g+('_random' if mode=='random' else '')],dtype=torch.long) for g in GROUPS}
                source_file=folder/'models'/f'{mode}_source_{seed}.pt'
                if not source_file.exists():
                    if mode=='base':
                        model.core.load_state_dict(torch.load(source_path(direction,seed),weights_only=True)['state_dict'])
                        meta=dict(reused=True,epochs=0,best_epoch=0)
                    else:
                        log,ep,initial=fit_model(model,data,groups,cfg,'source',seed)
                        pd.DataFrame(log).to_csv(folder/'logs'/f'{mode}_source_{seed}.csv',index=False)
                        meta=dict(reused=False,epochs=len(log),best_epoch=ep,initial_objective=initial)
                    torch.save(dict(state_dict=model.state_dict(),mode=mode,seed=seed,stage='source',**meta),source_file)
                for stage in ['frozen','adapted'] + (['target_only'] if mode=='base' else []):
                    path=folder/'models'/f'{mode}_{stage}_{seed}.pt'
                    predpath=folder/'predictions'/f'{mode}_{stage}_{seed}.csv'
                    if path.exists() and predpath.exists(): continue
                    seed_all(seed); model=RegimeModel(mode)
                    if stage!='target_only': model.load_state_dict(torch.load(source_file,weights_only=True)['state_dict'])
                    meta=dict(epochs=0,best_epoch=0)
                    if stage!='frozen':
                        log,ep,initial=fit_model(model,data,groups,cfg,'target',seed)
                        pd.DataFrame(log).to_csv(folder/'logs'/f'{mode}_{stage}_{seed}.csv',index=False)
                        meta=dict(epochs=len(log),best_epoch=ep,initial_objective=initial)
                    torch.save(dict(state_dict=model.state_dict(),mode=mode,seed=seed,stage=stage,**meta),path)
                    rows=[]
                    for g in GROUPS[-2:]:
                        pred=decode(infer(model,data[g+'_x'],groups[g]),data[g+'_current_log_T'],cfg).numpy()
                        m=mf[mf.group.eq(g)].sort_values('array_row').reset_index(drop=True)
                        for i,p in enumerate(pred): rows.append(dict(group=g,array_row=i,day=m.day.iloc[i],regime=int(ids[g][i]),truth=float(a[g+'_truth'][i]),prediction=float(p),persistence=float(np.expm1(a[g+'_current_log_T'][i]))))
                    pd.DataFrame(rows).to_csv(predpath,index=False)
                    print(direction,seed,mode,stage,'seconds',round(time.perf_counter()-started,1),flush=True)
    assert all(sha(p)==h for p,h in prep['input_hashes'].items())
    write(DEST/'run_complete.json',dict(status='completed',new_neural_fits=100,reused_source_checkpoints=10,elapsed_seconds=time.perf_counter()-started,protocol_hash=prep['protocol_hash']))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('phase',choices=['prepare','train'])
    args=parser.parse_args(); torch.set_num_threads(2)
    (prepare if args.phase=='prepare' else train)()
