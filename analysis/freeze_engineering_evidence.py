"""Read-back-verified complete analysis snapshot; raw full backup remains intact."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil
import torch
from train_response_transfer import ResponseModel

ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'analysis/outputs/engineering_acceptance_v1'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    if (DEST/'snapshot_reference.json').exists():raise RuntimeError('Evidence snapshot already sealed; do not overwrite it.')
    protocol=json.loads((DEST/'acceptance_protocol.json').read_text(encoding='utf-8'));modelchecks=[]
    for r in protocol['model_files']:
        path=DEST/r['frozen_file'];assert sha(path)==r['sha256']
        state=torch.load(path,weights_only=True)['state_dict'];m=ResponseModel();m.load_state_dict(state)
        assert sum(p.numel() for p in m.parameters())==3209 and all(torch.isfinite(t).all() for t in state.values())
        assert sha(ROOT/r['source'])==r['sha256'];modelchecks.append(dict(kind=r['kind'],seed=r['seed'],parameters=3209,hash_ok=True))
    stamp='20261101_'+datetime.now(timezone.utc).strftime('%H%M%S')
    snapshot=(ROOT/'_backups'/('engineering_evidence_'+stamp)).resolve()
    assert snapshot.is_relative_to((ROOT/'_backups').resolve()) and not snapshot.exists()
    snapshot.mkdir();source=ROOT/'analysis';files=sorted(p for p in source.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts)
    rows=[]
    for i,path in enumerate(files):
        rel=path.relative_to(ROOT);target=snapshot/'files'/rel
        target.parent.mkdir(parents=True,exist_ok=True);digest=sha(path);shutil.copy2(path,target)
        assert sha(target)==digest and sha(path)==digest
        rows.append(dict(source_relative=rel.as_posix(),backup_relative=target.relative_to(snapshot).as_posix(),bytes=path.stat().st_size,sha256=digest))
        if (i+1)%300==0:print('snapshot readback',i+1,'/',len(files),flush=True)
    manifest=snapshot/'manifest.jsonl'
    manifest.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    result=dict(status='verified',date='2026-11-01 Asia/Shanghai',scope='Complete analysis scripts/results/caches/models,excluding Python caches;raw source files remain covered by prior verified full workspace backup.',
        snapshot=str(snapshot),files=len(rows),bytes=sum(r['bytes'] for r in rows),all_files_sha256_readback=True,
        manifest_sha256=sha(manifest),frozen_baseline_checkpoints_verified=len(modelchecks),new_neural_fits=0,new_acceptance_scores=0)
    (snapshot/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (DEST/'snapshot_reference.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (ROOT/'_backups/ENGINEERING_LATEST.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (DEST/'freeze_verification.json').write_text(json.dumps(dict(status='passed',models=modelchecks,
        acceptance_protocol_sha256=sha(DEST/'acceptance_protocol.json'),evidence_snapshot_verified=True,
        old_data_preflight_rejected=json.loads((DEST/'old_data_rejection_check.json').read_text())['status']=='rejected_exposed_period',
        no_new_fitting=True),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
