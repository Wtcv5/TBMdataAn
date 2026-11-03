"""Descriptive diagnostics of frozen predictions; no fitting or model selection."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / 'outputs'
DEST = OUT / 'fixed_model_diagnostics_v1'
INPUTS = [OUT / 'paired_memory_v0/development_dataset.npz',
          OUT / 'paired_memory_v0/config.json',
          OUT / 'mechanism_probes_v1/query_manifest.csv',
          OUT / 'mechanism_probes_v1/predictions.csv',
          OUT / 'attention_modulation_v1/predictions.csv']
PAIRS = [('film_vs_attention', 'attention_state_film', 'attention_baseline'),
         ('product_vs_attention', 'attention_state_product', 'attention_baseline'),
         ('correct_vs_wrong', 'correct_source_memory', 'wrong_source_random_memory'),
         ('correct_vs_self_memory', 'correct_source_memory', 'self_memory'),
         ('attention_vs_persistence', 'attention_baseline', 'persistence')]


def features(raw, mf, cfg):
    rows = []
    for i, r in mf.iterrows():
        h = raw['history'][i]; h = h[h[:, -1] > 0]
        s = raw['source'][i]; s = s[s[:, -1] > 0]
        original = np.expm1(h[:, :4] * cfg['input_std'] + cfg['input_mean'])
        row = dict(query_index=i, bin_id=r.bin_id, split=r.split,
                   included=bool(r.probe_included), query_time=r.query_time,
                   source_age_days=(r.query_time-r.source_maturity).total_seconds()/86400,
                   target_duration_hours=(r.label_maturity-r.query_time).total_seconds()/3600,
                   history_points=len(h), source_positions=len(s),
                   history_span_seconds=-float(h[0, 4])*300,
                   target_n_mean=float(original[:, 2].mean()),
                   target_v_mean=float(original[:, 3].mean()),
                   history_variation=float(np.std(h[:, :4], axis=0).mean()),
                   source_variation=float(np.std(s[:, :4], axis=0).mean()),
                   state_mismatch=float(np.linalg.norm(h[:, 2:4].mean(0)-s[:, 2:4].mean(0))))
        # Features available at query time only. The completion duration is
        # retained as an outcome diagnostic, never a deployable gate feature.
        vector = np.r_[h[:, :4].mean(0), s[:, :4].mean(0)]
        row.update({f'vector_{j}':float(v) for j, v in enumerate(vector)})
        rows.append(row)
    f = pd.DataFrame(rows)
    cols = [f'vector_{j}' for j in range(8)]
    train = f.included & f.split.eq('train')
    x = f[cols].to_numpy(); tx = x[train]
    distance = np.sqrt(((x[:, None]-tx[None])**2).sum(-1))
    for j, i in enumerate(np.flatnonzero(train)):
        distance[i, j] = np.inf  # training reference uses leave-one-out distance
    f['training_distance'] = distance.min(1)
    thresholds = {}
    for name in ['source_age_days', 'history_variation', 'source_variation',
                 'state_mismatch', 'training_distance', 'target_v_mean']:
        q = np.quantile(f.loc[train, name], [.25, .5, .75])
        thresholds[name] = q.tolist()
        f[name+'_group'] = ['Q'+str(np.searchsorted(q, v, side='right')+1) for v in f[name]]
    for split in ['validation', 'evaluation']:
        ix = f.index[f.included & f.split.eq(split)]
        for block, part in enumerate(np.array_split(ix, 4), 1):
            f.loc[part, 'time_block'] = block
    return f, thresholds


def main():
    DEST.mkdir(exist_ok=True)
    hashes = {str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in INPUTS}
    raw = dict(np.load(INPUTS[0])); cfg = json.loads(INPUTS[1].read_text(encoding='utf-8'))
    mf = pd.read_csv(INPUTS[2], parse_dates=['query_time', 'source_maturity', 'label_maturity'])
    f, thresholds = features(raw, mf, cfg)
    p = pd.read_csv(INPUTS[3]); p = p[p.family.isin(['neural', 'baseline'])].drop(columns='family')
    p = p[p.model.isin({m for _, a, b in PAIRS for m in [a, b]})]
    added = pd.read_csv(INPUTS[4]); added = added[added.model.isin(['attention_baseline','attention_state_film','attention_state_product'])]
    p = pd.concat([p, added], ignore_index=True)
    assert not p.duplicated(['model','seed','split','query_index']).any()
    errors = []
    for target in ['F', 'T']:
        g = p.assign(abs_error=(p[target+'_pred']-p[target+'_true']).abs())
        g = g.groupby(['model','split','query_index'], as_index=False).agg(
            abs_error=('abs_error','mean'), seed_count=('seed','nunique'), truth=(target+'_true','first'))
        g['target'] = target; errors.append(g)
    errors = pd.concat(errors, ignore_index=True)
    assert errors.seed_count.eq(5).where(~errors.model.eq('persistence'), errors.seed_count.eq(1)).all()
    errors.to_csv(DEST/'query_errors.csv', index=False)
    f.to_csv(DEST/'query_conditions.csv', index=False)
    results = []; detail = []; robustness = []; concentration = []
    groupcols = [c for c in f if c.endswith('_group')] + ['time_block']
    for target in ['F', 'T']:
        e = errors[errors.target.eq(target)].pivot(index='query_index', columns='model', values='abs_error')
        for name, candidate, reference in PAIRS:
            d = f[f.included & ~f.split.eq('train')].copy().set_index('query_index')
            d['candidate_error'] = e.loc[d.index,candidate]
            d['reference_error'] = e.loc[d.index,reference]
            d['error_reduction'] = d.reference_error-d.candidate_error
            d['comparison'] = name; d['target'] = target
            detail.append(d.reset_index()[['query_index','bin_id','split','comparison','target','candidate_error','reference_error','error_reduction']])
            for split, s in d.groupby('split'):
                for column in ['all']+groupcols:
                    groups = [('all', s)] if column=='all' else s.groupby(column)
                    for label, g in groups:
                        results.append(dict(comparison=name,target=target,split=split,condition=column,group=label,
                                            n=len(g),candidate_MAE=g.candidate_error.mean(),reference_MAE=g.reference_error.mean(),
                                            improvement_percent=100*(1-g.candidate_error.mean()/g.reference_error.mean()),
                                            winning_queries=int(g.error_reduction.gt(0).sum())))
                for block in range(1,5):
                    g = s[s.time_block.ne(block)]
                    robustness.append(dict(comparison=name,target=target,split=split,removed_block=block,n=len(g),
                                           improvement_percent=100*(1-g.candidate_error.mean()/g.reference_error.mean())))
                # Absolute change concentration, defined for positive and negative outcomes alike.
                for count in [1,3,5]:
                    top = s.error_reduction.abs().nlargest(count).index
                    concentration.append(dict(comparison=name,target=target,split=split,top_queries=count,
                                              absolute_change_share=float(s.loc[top,'error_reduction'].abs().sum()/s.error_reduction.abs().sum()),
                                              total_error_reduction=float(s.error_reduction.sum()),
                                              top_signed_reduction=float(s.loc[top,'error_reduction'].sum())))
    pd.DataFrame(results).to_csv(DEST/'condition_metrics.csv',index=False)
    pd.concat(detail).to_csv(DEST/'paired_query_errors.csv',index=False)
    pd.DataFrame(robustness).to_csv(DEST/'block_removal_sensitivity.csv',index=False)
    pd.DataFrame(concentration).to_csv(DEST/'change_concentration.csv',index=False)
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    config = dict(input_hashes=hashes,thresholds_from_91_training_queries=thresholds,
                  aggregation='Mean absolute error over seeds within query, then equal query averaging; not ensemble prediction error',
                  comparisons=PAIRS,trained_models=0,
                  time_blocks='Four contiguous query-order blocks separately in validation and evaluation; sensitivity only, not confidence intervals',
                  outcome_only_fields=['target_duration_hours'],
                  limitations=['Repeated developmental data; no model or gate selected by subgroup performance',
                               'Feature associations are descriptive and do not establish causes',
                               'Source positions counts are token availability, not sensor correctness',
                               'Distances and activity summaries are candidate numerical descriptions, not geology labels'])
    (DEST/'config.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf-8')
    table = pd.DataFrame(results)
    print(table[(table.target=='T') & table.condition.isin(['all','time_block'])].to_string(index=False))


if __name__=='__main__':
    main()
