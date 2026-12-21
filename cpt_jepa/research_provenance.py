"""Snapshot the exact executing research source, including development changes."""
import hashlib
import importlib.metadata
import io
import json
import platform
import subprocess
import tarfile
from pathlib import Path


def snapshot(out,dataset):
    files=list(Path('cpt_jepa').rglob('*.py'))+list(Path('tests').glob('*.py'))+list(Path('third_party/ijepa/src').rglob('*.py'))
    files+=[Path(p) for p in ('pyproject.toml','Dockerfile','.gitmodules','WHOLE_JEPA_PROTOCOL.md','MAIN_FA_RA_PROTOCOL.md','third_party/ijepa/LICENSE') if Path(p).exists()]
    protocol=Path('results/benchmark_protocol')/dataset/'protocol.json'
    if dataset=='cifar100':protocol=Path('results/decouple/protocol.json')
    if protocol.exists():files.append(protocol)
    payloads={str(p):p.read_bytes() for p in sorted(files)};hashes={p:hashlib.sha256(data).hexdigest() for p,data in payloads.items()}
    code_hash=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest();directory=Path(out)/'provenance';directory.mkdir(parents=True,exist_ok=True)
    archive=directory/(code_hash+'.tar.gz')
    if not archive.exists():
        with tarfile.open(archive,'w:gz') as tar:
            for name,data in payloads.items():
                entry=tarfile.TarInfo(name);entry.size=len(data);entry.mode=0o644;tar.addfile(entry,io.BytesIO(data))
    try:
        dirty=subprocess.check_output(['git','status','--porcelain','--','cpt_jepa','tests','third_party','.gitmodules'],text=True).splitlines();git_status_available=True
    except (FileNotFoundError,subprocess.CalledProcessError):
        dirty=None;git_status_available=False
    versions={}
    for package in ('torch','torchvision','numpy','scipy','scikit-learn'):
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:pass
    result=dict(source_archive=str(archive),archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),source_tree_sha256=code_hash,
        file_sha256=hashes,dirty_scientific_paths=dirty,git_status_available=git_status_available,versions=versions,python=platform.python_version(),
        meaning='Archive and file hashes identify the exact implementation; git SHA alone may precede uncommitted development edits.')
    (directory/(code_hash+'.json')).write_text(json.dumps(result,indent=2)+'\n');return result
