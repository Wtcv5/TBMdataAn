"""Count causal command-history to20s torque-label windows, without fitting."""
import hashlib
import json
import numpy as np
import pandas as pd
from audit_response_controls import DEST, OUT


def main():
    cfg=json.loads((OUT/'engineering_transfer_v1/data_config.json').read_text());vs=np.datetime64(cfg['validation_start']);es=np.datetime64(cfg['evaluation_start'])
    rows=[];hashes={}
    for machine in ['TBM9','TBM10']:
        path=DEST/f'{machine}_commands.parquet';hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest();d=pd.read_parquet(path)
        t=d.time.to_numpy(dtype='datetime64[ns]');sid=d.source_id.to_numpy();valid=d.core_valid.to_numpy();cmd=d.command_candidate.to_numpy();n=len(d);ix=np.arange(n)
        dt=np.diff(t)/np.timedelta64(1,'s');linked=(dt>0)&(dt<=60)&(sid[1:]==sid[:-1])
        input_break=np.r_[True,~linked|~cmd[1:]|~cmd[:-1]]
        start=np.maximum.accumulate(np.where(input_break,ix,0));history=(ix-start>=3)&cmd&d.running.to_numpy()
        core_break=np.r_[True,~linked|~valid[1:]|~valid[:-1]];core_segment=np.cumsum(core_break)
        future=np.searchsorted(t,t+np.timedelta64(20,'s'),'left');safe=np.minimum(future,n-1)
        late=(t[safe]-t)/np.timedelta64(1,'s')
        eligible=history&(future<n)&(late>=20)&(late<=25)&valid[safe]&(core_segment[safe]==core_segment)
        split=np.full(n,'purged',dtype=object)
        split[(t<vs)&(t[safe]<vs)]='train';split[(t>=vs)&(t<es)&(t[safe]<es)]='validation';split[t>=es]='evaluation'
        for phase in ['train','validation','evaluation','purged']:
            good=eligible&(split==phase);take=np.flatnonzero(good)
            rows.append(dict(machine=machine,split=phase,eligible_windows=len(take),distinct_days=d.time[good].dt.floor('D').nunique(),
                             first_query=str(d.time.iloc[take[0]]) if len(take) else None,last_query=str(d.time.iloc[take[-1]]) if len(take) else None,
                             zero_torque_labels=int(d['T'].iloc[safe[take]].eq(0).sum()) if len(take) else 0))
    table=pd.DataFrame(rows);table.to_csv(DEST/'response_window_coverage.csv',index=False)
    (DEST/'response_window_protocol.json').write_text(json.dumps(dict(input_hashes=hashes,history='Current and previous3 true observations; command-candidate and core valid; same file;0<dt<=60; running query',
        label='First observed torque at20..25s, no interpolation; future commands never used; zero labels retained; no invalid core or long gap bridged',
        split='Original fixed chronological boundaries; target label before next boundary',
        meaning='Coverage audit for a response-knowledge probe, not a new model result or the5m main task',
        limitation='Adjacent windows correlated; candidate command semantics not certified'),indent=2),encoding='utf-8')
    print(table.to_string(index=False),flush=True)


if __name__=='__main__':main()
