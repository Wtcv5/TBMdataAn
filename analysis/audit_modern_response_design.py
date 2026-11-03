"""Training-only feasibility audit for sampling-aware response-context models."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent/'outputs'
BASE=OUT/'response_transfer_v1'
DEST=OUT/'modern_response_design_v1'


def main():
    DEST.mkdir(exist_ok=True);raw=np.load(BASE/'dataset.npz');mf=pd.read_csv(BASE/'manifest.csv',parse_dates=['query_time','history_start','label_time'])
    rows=[];intervals=[];availability=[]
    for group in ['source_train','source_validation','target_train','target_validation','target_evaluation']:
        x=raw[group+'_x'];dt=np.diff(x[:,:,6],axis=1)*60
        g=mf[mf.group.eq(group)].sort_values('array_row');span=(g.query_time-g.history_start).dt.total_seconds().to_numpy()
        assert np.allclose(dt.sum(1),span,atol=1e-3)
        rows.append(dict(group=group,n=len(x),dt_min=float(dt.min()),dt_median=float(np.median(dt)),dt_max=float(dt.max()),
                         history_seconds_median=float(np.median(span)),history_seconds_min=float(span.min()),history_seconds_max=float(span.max()),
                         non20_second_interval_fraction=float(np.mean(~np.isclose(dt,20,atol=.001))),
                         mixed_interval_window_fraction=float(np.mean(np.ptp(dt,axis=1)>.001))))
        vals,counts=np.unique(np.round(dt,3),return_counts=True)
        for val,count in zip(vals,counts):intervals.append(dict(group=group,seconds=float(val),count=int(count)))
        # Strictly earlier than the query's earliest history, not merely earlier than label time.
        support_group='source_train' if group.startswith('source') else 'target_train'
        supports=mf[mf.group.eq(support_group)].sort_values('label_time');times=supports.label_time.to_numpy()
        eligible=np.searchsorted(times,g.history_start.to_numpy(),side='left')
        availability.append(dict(group=group,support_group=support_group,allowed_support_labels=len(times),minimum_eligible=int(eligible.min()),median_eligible=float(np.median(eligible)),
                                 queries_with8_prior_pairs=int((eligible>=8).sum()),queries_with16_prior_pairs=int((eligible>=16).sum()),
                                 note='Time eligibility only; no target validation/evaluation responses added as context; no inference of same geology.'))
    pd.DataFrame(rows).to_csv(DEST/'sampling_audit.csv',index=False);pd.DataFrame(intervals).to_csv(DEST/'interval_counts.csv',index=False)
    pd.DataFrame(availability).to_csv(DEST/'context_availability.csv',index=False)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [BASE/'dataset.npz',BASE/'manifest.csv']}
    (DEST/'audit_verification.json').write_text(json.dumps(dict(status='passed',input_hashes=hashes,history_spans_match_manifest=True,new_training_fits=0,
        caveat='Existing development evaluation timing was inspected descriptively; this is not a new independent test. Context availability does not prove identifiability or model improvement.'),indent=2),encoding='utf-8')
    print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(availability).drop(columns='note').to_string(index=False))


if __name__=='__main__':main()
