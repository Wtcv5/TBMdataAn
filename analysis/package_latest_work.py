"""Build retained-model handoff and a lossless local research archive.

No model fitting. The full ZIP contains source/evidence/derived artifacts, but
not .git, original multi-GB exports, Python environments, or unrelated papers.
"""
import argparse
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RELEASE=ROOT/'releases/2026-11-03';TASK=ROOT/'analysis/outputs/twin56_regime_v1'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def write(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def handoff():
    folder=RELEASE/'retained_model';weights=folder/'weights';weights.mkdir(parents=True,exist_ok=True)
    direction='TBM6_to_TBM5';source=TASK/direction
    cfg=json.loads((source/'data_config.json').read_text(encoding='utf-8'))
    group=json.loads((source/'group_config.json').read_text(encoding='utf-8'))
    selection=json.loads((TASK/'validation_selection.json').read_text(encoding='utf-8'))
    selected=next(x for x in selection if x['direction']==direction and x['budget']==100)
    entries=[]
    for seed in range(42,47):
        src=source/'models'/f'source_regime_{seed}.pt';dst=weights/src.name
        shutil.copy2(src,dst);assert sha(src)==sha(dst)
        entries.append(dict(seed=seed,path='weights/'+dst.name,sha256=sha(dst),source_checkpoint=str(src.relative_to(ROOT)).replace('\\','/')))
    bundle=dict(format='tbm-retained-regime-v1',source_machine='TBM6',target_machine='TBM5',parameters=3165,
        feature_order=['F','T','n','v','relative_time_minutes'],history_steps=4,label_horizon_seconds=[20,25],
        normalization=cfg,regime=group,weights=entries,default_validation_selected_seed=selected['candidate_selected_seed'],
        scope='Retained small-gain retrospective prototype;100training+1000validationlabels;all5selected source weights,not target gradient improvement',
        reporting='1.58pct vs ordinary transfer and1.52pct vs persistence are mean per-seed errors,not an ensemble or the default single checkpoint score')
    write(folder/'bundle_config.json',bundle)
    mf=pd.read_csv(source/'manifest.csv');q=int(mf[mf.group.eq('target_validation')].sort_values('array_row').iloc[0].query_row)
    d=pd.read_parquet(ROOT/'analysis/outputs/data_capacity_v1/TBM5_capacity.parquet')
    d.iloc[q-3:q+1][['time','machine','source_id','F','T','n','v']].to_csv(folder/'example_window.csv',index=False,lineterminator='\n')
    packages=['numpy','pandas','torch','scikit-learn','pyarrow','matplotlib','openpyxl','joblib','threadpoolctl']
    versions={name:importlib.metadata.version(name) for name in packages}
    write(RELEASE/'environment.json',dict(python=sys.version,packages=versions,device='CPU',training_threads=2))
    requirements='--extra-index-url https://download.pytorch.org/whl/cpu\n'+'\n'.join(f'{name}=={version}' for name,version in versions.items())+'\n'
    (RELEASE/'requirements-snapshot.txt').write_text(requirements,encoding='utf-8')
    print('Retained model handoff prepared:5source checkpoints,validation-selected default seed',bundle['default_validation_selected_seed'])


def archive(output):
    output=Path(output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise RuntimeError('Refusing to overwrite an existing evidence archive')
    candidates=[ROOT/'README.md',ROOT/'.gitignore',ROOT/'.gitattributes']
    candidates+=[p for p in (ROOT/'analysis').rglob('*') if p.is_file() and not any(x in p.parts for x in ['__pycache__','.pytest_cache','reproduction']) and p.suffix not in ['.pyc','.pyo']]
    candidates+=[p for p in (ROOT/'releases').rglob('*') if p.is_file()]
    candidates+=[p for p in (ROOT/'data/raw').rglob('*') if p.is_file() and p.suffix!='.zip']
    candidates=sorted(set(candidates),key=lambda p:p.relative_to(ROOT).as_posix())
    manifest={p.relative_to(ROOT).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in candidates}
    commit=subprocess.run(['git','-c','safe.directory='+str(ROOT),'rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
    record=dict(format='tbm-full-evidence-archive-v1',date='2026-11-03',git_commit=commit,
        files=len(candidates),uncompressed_bytes=sum(x['bytes'] for x in manifest.values()),
        exclusions=['.git','originalTBMDataexports','rawLFSziparchives','Pythoncaches/environments','unrelatedrootPDFpapers','previous_backups'],
        artifact_hash_scope='Exact working-tree bytes;preserves historical CSVlineendings and forensic SHA256 references',artifacts=manifest)
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for i,p in enumerate(candidates,1):
            z.write(p,p.relative_to(ROOT).as_posix())
            if i%1000==0:print('ARCHIVE',i,'/',len(candidates),flush=True)
        z.writestr('PACKAGE_MANIFEST.json',json.dumps(record,ensure_ascii=False,indent=2).encode('utf-8'))
    receipt=dict(status='built_awaiting_independent_verification',archive=str(output),sha256=sha(output),bytes=output.stat().st_size,
        files=len(candidates),uncompressed_bytes=record['uncompressed_bytes'],git_commit=commit,
        contains_original_raw_archives=False,contains_model_weights_and_window_predictions=True)
    write(output.with_suffix('.verification.json'),receipt)
    print(json.dumps(receipt,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['handoff','archive'])
    parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.phase=='handoff':handoff()
    else:
        if args.output is None:raise ValueError('--output required for archive')
        archive(args.output)


if __name__=='__main__':main()
