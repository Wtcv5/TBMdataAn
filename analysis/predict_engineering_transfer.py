"""Predict a candidate section mean from already cleaned, causal observations."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from audit_twin_value import new_model
from prepare_engineering_transfer import DEST


def predict(payload):
    cfg=json.loads((DEST/'data_config.json').read_text());selected=json.loads((DEST/'replay_model.json').read_text())
    q=pd.Timestamp(payload['query_time']);archive=payload['source_archive']
    if pd.Timestamp(archive['completed_at'])>q:raise ValueError('Source archive is not available at query time')
    if int(archive['bin_id'])!=int(payload['bin_id']):raise ValueError('Source and target candidate bins differ')
    history=pd.DataFrame(payload['history']);history['time']=pd.to_datetime(history.time)
    columns=['F','T','n','v'];values=history[columns].to_numpy(float)
    if len(history)<4 or not np.isfinite(values).all() or (values<0).any():raise ValueError('At least4 finite nonnegative history observations required')
    if history.file_id.nunique()!=1:raise ValueError('History crosses a file boundary')
    if history.time.iloc[-1]!=q or history.time.lt(q-pd.Timedelta(seconds=300)).any() or history.time.gt(q).any():raise ValueError('History must end at query and lie within300seconds')
    intervals=history.time.diff().dt.total_seconds().dropna()
    if intervals.le(0).any() or intervals.gt(60).any():raise ValueError('History must be chronological with gaps no greater than60seconds')
    if (values[-1]<=0).any():raise ValueError('Query must be a running start with four positive signals')
    h=np.zeros((32,6),dtype=np.float32);tail=history.iloc[-32:];valid=tail[columns].to_numpy(float)
    h[-len(tail):,:4]=(np.log1p(valid)-np.array(cfg['input_mean']))/np.array(cfg['input_std'])
    h[-len(tail):,4]=(tail.time-q).dt.total_seconds()/300;h[-len(tail):,5]=1
    src=np.zeros((5,6),dtype=np.float32);positions=set()
    for record in archive['positions']:
        offset=int(record['offset']);vals=np.array([record[c] for c in columns],dtype=float)
        if offset!=record['offset'] or offset not in range(5) or offset in positions:raise ValueError('Distinct integer source offsets0..4 required')
        if not np.isfinite(vals).all() or (vals<=0).any():raise ValueError('Source position averages must be finite positive values')
        src[offset,:4]=(np.log1p(vals)-np.array(cfg['input_mean']))/np.array(cfg['input_std']);src[offset,4]=offset/4;src[offset,5]=1;positions.add(offset)
    if len(positions)<4:raise ValueError('At least4 observed source positions required')
    model=new_model('twin_attention');model.load_state_dict(torch.load(DEST/selected['checkpoint'],weights_only=True)['state_dict']);model.eval()
    with torch.no_grad():z=model(dict(history=torch.tensor(h[None]),source=torch.tensor(src[None]))).numpy()[0]
    answer=np.maximum(0,np.expm1(np.clip(z*np.array(cfg['label_log_std'])+np.array(cfg['label_log_mean']),-20,20)))
    return dict(query_time=str(q),bin_id=int(payload['bin_id']),F_mean=float(answer[0]),T_mean=float(answer[1]),
                unit_basis='original export units',quantity='candidate5m equal-position running mean; not instantaneous peak',
                model='twin_attention',seed=selected['seed'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',required=True);parser.add_argument('--output');args=parser.parse_args()
    torch.set_num_threads(2);result=predict(json.loads(Path(args.input).read_text(encoding='utf-8')));text=json.dumps(result,indent=2,ensure_ascii=False)
    if args.output:Path(args.output).write_text(text,encoding='utf-8')
    print(text)


if __name__=='__main__':main()
