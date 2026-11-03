"""Local full workspace snapshot with read-back checks; never deletes sources."""
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    base=ROOT/'_backups';base.mkdir(exist_ok=True)
    destination=base/('before_response_transfer_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    assert destination.resolve().is_relative_to(base.resolve())
    destination.mkdir();files=destination/'files';files.mkdir()
    excluded={'_backups','__pycache__','.pytest_cache'}
    sources=sorted(p for p in ROOT.rglob('*') if p.is_file() and not any(part in excluded for part in p.relative_to(ROOT).parts))
    started=time.perf_counter();last=started;copied=0;verified=0;records=[]
    total=sum(p.stat().st_size for p in sources)
    print(json.dumps(dict(backup=str(destination),source_files=len(sources),source_bytes=total)),flush=True)
    for n,source in enumerate(sources,1):
        relative=source.relative_to(ROOT);parts=relative.parts
        # Preserve repository metadata without creating a nested active .git.
        saved_relative=Path('_git_metadata',*parts[1:]) if parts[0]=='.git' else relative
        target=files/saved_relative;target.parent.mkdir(parents=True,exist_ok=True)
        before=source.stat();digest=hashlib.sha256()
        with source.open('rb') as reader,target.open('xb') as writer:
            while True:
                block=reader.read(8*1024*1024)
                if not block:break
                digest.update(block);writer.write(block);copied+=len(block)
                if time.perf_counter()-last>=10:
                    print(json.dumps(dict(phase='copy',files_done=n-1,files_total=len(sources),copied_GB=round(copied/1e9,3),verified_GB=round(verified/1e9,3),elapsed_seconds=round(time.perf_counter()-started,1))),flush=True);last=time.perf_counter()
        after=source.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise RuntimeError(f'Source changed during snapshot: {relative}')
        check=hashlib.sha256()
        with target.open('rb') as reader:
            while True:
                block=reader.read(8*1024*1024)
                if not block:break
                check.update(block);verified+=len(block)
                if time.perf_counter()-last>=10:
                    print(json.dumps(dict(phase='readback',files_done=n-1,files_total=len(sources),copied_GB=round(copied/1e9,3),verified_GB=round(verified/1e9,3),elapsed_seconds=round(time.perf_counter()-started,1))),flush=True);last=time.perf_counter()
        assert check.hexdigest()==digest.hexdigest() and target.stat().st_size==before.st_size
        os.utime(target,ns=(before.st_atime_ns,before.st_mtime_ns))
        records.append(dict(source_relative=str(relative),backup_relative=str(Path('files')/saved_relative),bytes=before.st_size,sha256=digest.hexdigest(),source_mtime_ns=before.st_mtime_ns))
    # Ensure files copied early did not subsequently change during this snapshot.
    for r in records:
        st=(ROOT/r['source_relative']).stat()
        assert (st.st_size,st.st_mtime_ns)==(r['bytes'],r['source_mtime_ns'])
    manifest=destination/'manifest.jsonl'
    with manifest.open('w',encoding='utf-8') as stream:
        for r in records:stream.write(json.dumps(r,ensure_ascii=False)+'\n')
    result=dict(status='verified',root=str(ROOT),backup=str(destination),files=len(records),bytes=total,
                elapsed_seconds=time.perf_counter()-started,sha256_readback_all_files=True,
                repository_metadata='Source .git is preserved as files/_git_metadata; restore to .git when reconstructing a repository',
                excluded=['_backups','__pycache__','.pytest_cache'],manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    (destination/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (base/'LATEST.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (destination/'RESTORE.md').write_text('Restore files/ to a separate working directory. The files/_git_metadata directory contains the original .git metadata; rename that copy to .git when reconstructing the repository. Do not overlay an active workspace without reviewing changes. Every regular source file except the listed transient/backup directories is preserved and SHA-256 read-back verified.\n',encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
