"""Freeze existing engineering baselines and audit independent-data availability."""
from pathlib import Path
import hashlib,json,re,shutil
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'analysis/outputs';DEST=OUT/'engineering_acceptance_v1'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write(obj,path):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    DEST.mkdir(exist_ok=True)
    if (DEST/'acceptance_protocol.json').exists():
        raise RuntimeError('Acceptance bundle is already frozen; create a new version instead of overwriting it.')
    fullbackup=json.loads((ROOT/'_backups/LATEST.json').read_text());lookup={}
    with (Path(fullbackup['backup'])/'manifest.jsonl').open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line);lookup[row['source_relative'].replace('\\','/')]=row
    audit=pd.read_csv(OUT/'file_audit.csv');old={r.file.replace('\\','/'):r for _,r in audit.iterrows()}
    rawroot=ROOT/'TBMData/TBMData';inventory=[]
    rawfiles=sorted(p for p in rawroot.rglob('tbm_data*.csv') if 'codes' not in p.parts and 'common_using' not in p.parts)
    for i,path in enumerate(rawfiles):
        relative=path.relative_to(rawroot).as_posix();key=path.relative_to(ROOT).as_posix();digest=sha(path);prior=lookup.get(key)
        inventory.append(dict(file=relative,bytes=path.stat().st_size,sha256=digest,
            in_original_audit=relative in old,bytes_match_audit=relative in old and int(old[relative]['bytes'])==path.stat().st_size,
            matches_full_backup=bool(prior and prior['sha256']==digest)))
        if (i+1)%250==0:print('raw provenance checked',i+1,'/',len(rawfiles),flush=True)
    inv=pd.DataFrame(inventory);inv.to_csv(DEST/'raw_provenance_inventory.csv',index=False)
    missing=set(old)-set(inv.file)
    split=pd.read_csv(OUT/'split_manifest.csv');directory=pd.read_csv(OUT/'directory_audit.csv')
    directory['machine']=directory.source.str.extract(r'^(TBM\d+)')
    bounds=directory.groupby('machine').agg(raw_start=('time_min','min'),raw_end=('time_max','max')).reset_index()
    bounds=bounds.merge(split[['machine','validation_end_exclusive','test_end']],on='machine',how='left')
    bounds['supported_frozen_task']=bounds.machine.eq('TBM9')
    bounds['paired_device']=bounds.machine.isin(['TBM9','TBM10'])
    bounds['after_declared_development_seconds']=(pd.to_datetime(bounds.raw_end)-pd.to_datetime(bounds.test_end)).dt.total_seconds()
    bounds['declared_period_caveat']='Declared prior test periods treated as exposed wholesale; unseen subsamples inside them are not independent temporal tests.'
    bounds.to_csv(DEST/'time_exposure_boundaries.csv',index=False)
    exposures=[]
    for path in sorted((OUT/'predictions').glob('*.parquet')):
        machine=re.search(r'_(TBM\d+)_',path.name).group(1);cols=pq.read_schema(path).names
        if 'origin' not in cols or 'target_time' not in cols:continue
        d=pd.read_parquet(path,columns=['origin','target_time'])
        exposures.append(dict(file=str(path.relative_to(OUT)),machine=machine,rows=len(d),
            first_query=str(d.origin.min()),last_query=str(d.origin.max()),last_label=str(d.target_time.max()),scope='original_reported_baseline_predictions'))
    for rel in ['response_transfer_v1/manifest.csv','operation_reverse_v1/manifest.csv',
                'power_transport_v1/TBM10_to_TBM9/manifest.csv','power_transport_v1/TBM9_to_TBM10/manifest.csv']:
        path=OUT/rel;d=pd.read_csv(path)
        for (machine,group),g in d.groupby(['machine','group']):
            exposures.append(dict(file=rel,machine=machine,rows=len(g),first_query=str(g.query_time.min()),last_query=str(g.query_time.max()),last_label=str(g.label_time.max()),scope=group))
    pd.DataFrame(exposures).to_csv(DEST/'known_evaluation_exposure.csv',index=False)
    # Freeze all5seeds of the original matched-budget baselines; no new winner selection.
    models=DEST/'models';models.mkdir(exist_ok=True);frozen=[]
    for kind,prefix in [('source_pretrained','pretrain_full'),('uniform_transfer','transfer_full'),('target_only','target_only_full')]:
        for seed in [42,43,44,45,46]:
            source=OUT/'response_transfer_v1/models'/f'{prefix}_{seed}.pt';target=models/f'{kind}_{seed}.pt';shutil.copy2(source,target)
            assert sha(source)==sha(target)
            frozen.append(dict(kind=kind,seed=seed,source=str(source.relative_to(ROOT)),frozen_file=str(target.relative_to(DEST)),sha256=sha(target),bytes=target.stat().st_size))
    for name in ['data_config.json','training_protocol.json']:
        shutil.copy2(OUT/'response_transfer_v1'/name,DEST/name)
    source_dir=DEST/'source';source_dir.mkdir(exist_ok=True)
    for name in ['train_response_transfer.py','prepare_response_transfer.py']:
        shutil.copy2(ROOT/'analysis'/name,source_dir/name)
    cutoff={r.machine:r.test_end for _,r in bounds[bounds.paired_device].iterrows()}
    next_start={k:str(pd.Timestamp(v).floor('D')+pd.Timedelta(days=2)) for k,v in cutoff.items()}
    protocol=dict(status='frozen_awaiting_independent_data',date='2026-11-01 Asia/Shanghai',
        task='Existing20..25s TBM10source toTBM9target torque forecasting, four actual observations,3209parameter GRU',
        models=['persistence','target_only','source_pretrained','uniform_transfer'],seeds=[42,43,44,45,46],
        model_selection='All5predeclared seeds; report mean per-seed errors,never ensemble predictions or choose best development seed. No new fitting,calibration,gating or model selection on acceptance data.',
        budgets='Original100targettrainlabels,1000targetvalidationlabels,5000source train and800source validation; source-pretrained also used target100normalizers,notzero-target-label',
        supported_machine='TBM9',other_machine_policy='Other equipment/direction needs a separately preregistered matched-budget recipe,not direct reuse of TBM9 target-only checkpoint as its comparator.',
        previous_declared_exposure_end=cutoff,earliest_new_history_start=next_start,
        period='First30calendar days of genuinely new post-boundary batch,chosen by timestamps before scoring;report shorter coverage rather than extending after outcomes. No carving unused subsamples from known development periods.',
        provenance='New export batch with verified device/source and consistent measurement definitions; timestamps alone do not certify independence. OriginalCSV/Excel/backups/segmented copies cannot count as new data.',
        eligibility='Use original4history20..25s label/nointerpolation/same-source/gap<=60s/commandcandidate rules; preserve all futurezero labels. Prior raw candidates are not certified SI physics.',
        metrics='Raw-unit MAE/RMSE per device, paired relativeMAE to persistence,target-only,source-pretrained;day-block descriptive intervals,allseeds and stop-label accounting. No allseed/pvalue-only success criterion.',
        engineering_success='Useful repeatable reduction over both persistence and target-only on the locked period;source-pretrained comparison separates pretraining from adaptation. Scoped input-defined benefit can be reported with coverage; no control/safety claim without labels.',
        no_independent_data='Do not produce acceptance scores,rename currentdevelopment or fit new models. Freeze evidence and report missing independent interval explicitly.',
        closed_mechanisms='All previously rejected algorithm branches stay closed; this is engineering verification,not new method search.',
        model_files=frozen)
    write(protocol,DEST/'acceptance_protocol.json')
    independent_available=bool(((bounds.machine.eq('TBM9'))&(bounds.after_declared_development_seconds>0)).any())
    result=dict(status='no_eligible_independent_local_period' if not independent_available else 'new_tail_requires_provenance_review',
        raw_files=len(inv),new_raw_files=int((~inv.in_original_audit).sum()),missing_raw_files=len(missing),
        raw_bytes_changes=int((~inv.bytes_match_audit).sum()),raw_files_not_matching_verified_full_backup=int((~inv.matches_full_backup).sum()),
        paired_raw_ends={r.machine:r.raw_end for _,r in bounds[bounds.paired_device].iterrows()},
        paired_declared_development_ends=cutoff,new_neural_fits=0,new_acceptance_scores=0,
        frozen_baseline_checkpoints=len(frozen),supported_frozen_task_independent_data_available=independent_available,
        caveat='Noeligibleindependentperiod for the frozen paired20s task;not a claim that every sensor record on every machine was scored.')
    write(result,DEST/'availability_decision.json')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
