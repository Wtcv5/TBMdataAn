"""Audit causal same-candidate-section source responses for fixed target queries."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from prepare_response_transfer import eligible

OUT=Path(__file__).resolve().parent/'outputs';DEST=OUT/'twin_response_chain_v1'


def main():
    DEST.mkdir(exist_ok=True)
    sp=OUT/'response_knowledge_v1/TBM10_commands.parquet';tp=OUT/'response_knowledge_v1/TBM9_commands.parquet'
    ep=OUT/'g0_geometry_availability/TBM10_cell_episodes_5m.csv';mp=OUT/'response_transfer_v1/manifest.csv'
    cfg=json.loads((OUT/'engineering_transfer_v1/data_config.json').read_text());s=pd.read_parquet(sp);t=pd.read_parquet(tp)
    e=pd.read_csv(ep,parse_dates=['entry_time','completion_time']).set_index('bin_id');m=pd.read_csv(mp,parse_dates=['query_time','history_start'])
    # Candidate archive qualification reuses geometric closure/coverage, not target labels.
    e=e[e.bounded_crossing.eq(True)&e.active_positions.ge(4)&e.completion_time.notna()]
    ix,future,_=eligible(s,np.datetime64(cfg['validation_start']),np.datetime64(cfg['evaluation_start']))
    bank={};source_rows=[]
    for i in ix:
        positions=s.position_candidate.iloc[i-3:i+1].to_numpy(float);label=future[i];lp=s.position_candidate.iloc[label]
        if not np.isfinite(positions).all() or not np.isfinite(lp):continue
        key=int(np.floor(positions[-1]/5))
        if key not in e.index or not np.all(np.floor(positions/5)==key) or int(np.floor(lp/5))!=key:continue
        row=e.loc[key]
        if s.time.iloc[i-3]<row.entry_time or s.time.iloc[label]>=row.completion_time:continue
        bank[key]=bank.get(key,0)+1
        source_rows.append(dict(bin_id=key,query_row=int(i),label_row=int(label),history_start=s.time.iloc[i-3],label_time=s.time.iloc[label],archive_maturity=row.completion_time))
    records=[]
    for r in m[m.machine.eq('TBM9')].itertuples():
        pos=float(t.position_candidate.iloc[r.query_row]);status='no_candidate_position';key=None;maturity=pd.NaT;count=0
        assert t.time.iloc[r.query_row]==r.query_time and int(t.source_id.iloc[r.query_row])==r.source_id
        if np.isfinite(pos):
            key=int(np.floor(pos/5));status='no_qualified_source_archive'
            if key in e.index:
                maturity=e.loc[key].completion_time;count=bank.get(key,0)
                if maturity>=r.history_start:status='source_not_mature_before_history'
                elif count==0:status='no_source_short_response_pairs'
                else:status='causal_candidate_source_available'
        records.append(dict(group=r.group,array_row=r.array_row,query_time=r.query_time,history_start=r.history_start,
                            candidate_bin=key,source_maturity=maturity,source_response_pairs=count,status=status))
    result=pd.DataFrame(records);result.to_csv(DEST/'target_source_link_manifest.csv',index=False)
    pd.DataFrame(source_rows).to_csv(DEST/'source_response_pair_manifest.csv',index=False)
    summary=result.groupby(['group','status']).size().rename('queries').reset_index();summary.to_csv(DEST/'coverage.csv',index=False)
    good=result[result.status.eq('causal_candidate_source_available')]
    assert good.source_maturity.lt(good.history_start).all()
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [sp,tp,ep,mp]}
    (DEST/'audit_verification.json').write_text(json.dumps(dict(status='passed',input_hashes=hashes,source_response_pairs=len(source_rows),source_sections=len(bank),
        target_query_count=len(result),causal_candidate_queries=len(good),new_training_fits=0,
        caveat='Candidate 5m integer-position correspondence is not certified common chainage/geology. Source response pairs exceed the prior5000training-window budget and need matched-information baselines. Target labels/positions after query never used for admission.'),indent=2),encoding='utf-8')
    print(summary.to_string(index=False));print('source response pairs',len(source_rows),'sections',len(bank))


if __name__=='__main__':main()
