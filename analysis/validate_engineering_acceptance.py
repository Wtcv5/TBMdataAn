"""Timestamp-only independence preflight. Never scores or trains a model."""
from pathlib import Path
import argparse,hashlib,json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'analysis/outputs/engineering_acceptance_v1'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',required=True);parser.add_argument('--machine',required=True)
    parser.add_argument('--output',default='data_preflight.json');args=parser.parse_args()
    protocol=json.loads((DEST/'acceptance_protocol.json').read_text(encoding='utf-8'));path=Path(args.input).resolve()
    if path.suffix.lower()=='.parquet':times=pd.read_parquet(path,columns=['time']).time
    else:times=pd.read_csv(path,usecols=['time']).time
    t=pd.to_datetime(times,errors='coerce');boundary=protocol['earliest_new_history_start'].get(args.machine)
    result=dict(input=str(path),machine=args.machine,records=len(t),first_time=str(t.min()),last_time=str(t.max()),invalid_timestamps=int(t.isna().sum()),
        required_history_start=boundary,new_neural_fits=0,predictions_generated=0,acceptance_scores_generated=0,
        label_values_read=False,provenance_certified=False)
    if boundary is None or args.machine!=protocol['supported_machine']:
        result.update(status='unsupported_frozen_task',reason='This bundle is for TBM10source to TBM9target; another device requires a separately frozen matched-budget recipe.')
    elif not len(t) or t.isna().any():result.update(status='invalid_timestamps',reason='Empty or unparseable timestamps; no scoring permitted.')
    elif (t<pd.Timestamp(boundary)).any():
        result.update(status='rejected_exposed_period',old_or_embargo_records=int((t<pd.Timestamp(boundary)).sum()),
            reason='Batch contains already exposed or embargo-period timestamps; cannot relabel as independent acceptance data.')
    else:
        result.update(status='needs_provenance_and_schema_review',
            reason='Date gate passed, but dates alone cannot certify independence. Verify exporter/device/measurement continuity and previous use before any scoring.')
    out=DEST/Path(args.output).name;out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
