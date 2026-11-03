"""Verify canonical Git deliverables or an exact-byte local evidence ZIP."""
import argparse
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];RELEASE=ROOT/'releases/2026-11-03'
SELF_EXCLUDED={'releases/2026-11-03/git_artifacts.json','releases/2026-11-03/release_verification.json'}


def git(*args,input=None):
    return subprocess.run(['git','-c','safe.directory='+str(ROOT),*args],cwd=ROOT,input=input,capture_output=True,check=True).stdout


def in_scope(path):
    return path not in SELF_EXCLUDED and (path in ['README.md','.gitignore','.gitattributes'] or path.startswith(('analysis/','releases/')) or (path.startswith('data/raw/') and not path.endswith('.zip')))


def index_entries():
    rows={}
    for record in git('ls-files','--stage','-z').split(b'\0'):
        if not record:continue
        meta,path=record.split(b'\t',1);mode,oid,stage=meta.decode().split()
        if stage!='0':raise RuntimeError('Unmerged index entries')
        name=path.decode('utf-8')
        if in_scope(name):rows[name]=oid
    return rows


def tree_entries(ref):
    rows={}
    for record in git('ls-tree','-r','-z',ref).split(b'\0'):
        if not record:continue
        meta,path=record.split(b'\t',1);mode,kind,oid=meta.decode().split();name=path.decode('utf-8')
        if in_scope(name):rows[name]=oid
    return rows


def blob_digests(oids):
    unique=sorted(set(oids));raw=git('cat-file','--batch',input=('\n'.join(unique)+'\n').encode('ascii'));stream=io.BytesIO(raw);result={}
    for expected in unique:
        header=stream.readline().decode().strip().split();oid,kind,size=header
        if oid!=expected or kind!='blob':raise RuntimeError('Unexpected Git object')
        size=int(size);content=stream.read(size);assert stream.read(1)==b'\n' and len(content)==size
        result[oid]=dict(bytes=size,sha256=hashlib.sha256(content).hexdigest())
    return result


def make_manifest():
    entries=index_entries();digests=blob_digests(entries.values())
    base=git('rev-parse','HEAD').decode().strip();branch=git('branch','--show-current').decode().strip()
    result=dict(format='tbm-git-release-v1',date='2026-11-03',base_commit_before_packaging=base,branch=branch,
        scope='Code,research reports,metrics,protocols,figures and raw-source metadata;ignored binaries/caches/per-window predictions live in local full ZIP.',
        hash_scope='Canonical Git blob bytes after .gitattributes normalization;not historical working-tree forensic hashes',
        self_excluded=sorted(SELF_EXCLUDED),files=len(entries),bytes=sum(digests[oid]['bytes'] for oid in entries.values()),
        artifacts={name:dict(git_blob=oid,**digests[oid]) for name,oid in sorted(entries.items())})
    (RELEASE/'git_artifacts.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Canonical Git manifest generated:',len(entries),'files')


def verify_git(index=False,output=None):
    m=json.loads((RELEASE/'git_artifacts.json').read_text(encoding='utf-8'));actual=index_entries() if index else tree_entries('HEAD')
    expected={name:e['git_blob'] for name,e in m['artifacts'].items()}
    if actual!=expected:raise RuntimeError('Git paths/blob IDs differ from release manifest')
    d=blob_digests(actual.values())
    for name,entry in m['artifacts'].items():assert d[entry['git_blob']]=={k:entry[k] for k in ['bytes','sha256']},name
    result=dict(status='passed',scope='index' if index else 'HEAD',files=len(actual),canonical_bytes=m['bytes'],new_neural_fits=0)
    if output:Path(output).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


def verify_archive(path):
    path=Path(path);count=0
    with zipfile.ZipFile(path) as z:
        m=json.loads(z.read('PACKAGE_MANIFEST.json'))
        if set(z.namelist())!=set(m['artifacts'])|{'PACKAGE_MANIFEST.json'}:raise RuntimeError('Archive entry set mismatch')
        for name,entry in m['artifacts'].items():
            h=hashlib.sha256();size=0
            with z.open(name) as f:
                for block in iter(lambda:f.read(1048576),b''):h.update(block);size+=len(block)
            assert size==entry['bytes'] and h.hexdigest()==entry['sha256'],name
            count+=1
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    result=dict(status='verified',archive=str(path.resolve()),files=count,uncompressed_bytes=m['uncompressed_bytes'],bytes=path.stat().st_size,
        sha256=h.hexdigest(),git_commit=m['git_commit'],contains_model_weights_and_window_predictions=True,contains_original_raw_archives=False)
    path.with_suffix('.verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--make-manifest',action='store_true');p.add_argument('--index',action='store_true')
    p.add_argument('--archive',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.make_manifest:make_manifest()
    elif a.archive:verify_archive(a.archive)
    else:verify_git(a.index,a.output)


if __name__=='__main__':main()
