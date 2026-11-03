"""Audit independent support proxies; no assumption of independent windows."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent/'outputs';DEST=OUT/'minimal_twin_dynamics_v1';BASE=OUT/'twin_operator_transport_v1'


def main():
    DEST.mkdir(exist_ok=True);m=pd.read_csv(BASE/'query_manifest.csv',parse_dates=['history_start','query_time','label_time'])
    tr=m[m.group.eq('target_train')].sort_values('history_start');a=np.load(BASE/'dataset.npz');ix=tr.array_row.to_numpy()
    section=tr.groupby('candidate_bin').agg(windows=('array_row','size'),first=('query_time','min'),last=('query_time','max'));section.to_csv(DEST/'training_sections.csv')
    day=tr.groupby(tr.query_time.dt.date).size().rename('windows');day.to_csv(DEST/'training_days.csv')
    rows=[]
    for r in tr.itertuples():
        rows.append(dict(array_row=r.array_row,candidate_bin=r.candidate_bin,day=str(r.query_time.date()),truth=float(a['query_truth'][r.array_row]),
            current_T=float(np.expm1(a['query_current_log_T'][r.array_row])),raw_log_delta=float(np.log1p(a['query_truth'][r.array_row])-a['query_current_log_T'][r.array_row])))
    pd.DataFrame(rows).to_csv(DEST/'training_responses.csv',index=False)
    start=tr.history_start.to_numpy();end=tr.label_time.to_numpy();overlaps=sum(start[1:]<=end[:-1])
    result=dict(training_windows=len(tr),candidate_sections=len(section),days=len(day),first_query=str(tr.query_time.min()),last_label=str(tr.label_time.max()),
        overlapping_intervals=int(overlaps),largest_section_windows=int(section.windows.max()),future_stop_zero_labels=int((a['query_truth'][ix]==0).sum()),
        caveat='Disjoint intervals and20candidate sections do not establish20independent geologies or identify causal machine parameters.')
    (DEST/'support_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
