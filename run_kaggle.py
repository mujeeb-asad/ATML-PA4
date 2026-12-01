# kaggle runner for task 3 (kaggle t4 x2), the counterpart of run_modal.py. everything is driven from this directory
# with the kaggle cli (logged in through ~/.kaggle):
#
# 1. package the code and the data task 3 reads into a private kaggle dataset (re-run after any code change):
#        python run_kaggle.py upload
# 2. push a kernel that runs stages of task3_specdec/launch.py on the two t4s. --after names earlier kernels whose
#    outputs (results/, outputs/ adapters and pool) are restored first, so stages can run as separate kernels:
#        python run_kaggle.py push --name t3-smoke --stages setup distill eval analysis --smoke
#        python run_kaggle.py push --name t3-setup --stages setup
#        python run_kaggle.py push --name t3-distill --stages distill --after t3-setup
#        python run_kaggle.py push --name t3-eval --stages eval analysis --after t3-setup t3-distill
# 3. follow and fetch:
#        python run_kaggle.py status --name t3-setup
#        python run_kaggle.py pull --name t3-setup        (-> kaggle_out/<name>/, results merged into results/)
#
# inside the kernel (entry.py, written by push): pinned installs (torch 2.8.0 cu126, transformers 4.57.1,
# huggingface_hub 0.36.2), the code tarball unpacked to /kaggle/working/ATML-PA4, earlier outputs restored, the hugging
# face cache on /kaggle/tmp, the launcher run, merged checkpoints deleted before the output is saved (they are rebuilt
# from the adapters on demand)

import argparse
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).parent
USER = 'mujeebasad'
DATASET = 'atml-pa4-task3-code'
BUILD = ROOT / 'kaggle_build'
ACCELERATOR = 'NvidiaTeslaT4' #kaggle's t4 machine, two tesla t4s (checked with a probe kernel)

#what the kernel needs from this repository (code, configs, the course data task 3 reads, the revision lock)
INCLUDE = ['common', 'configs', 'task3_specdec', 'requirements.txt', 'datasets/scripts', 'datasets/data/short_form',
           'datasets/data/public_manifests', 'datasets/data/local_source_revisions.json',
           'datasets/data/public_locked/gsm8k_train_locked.jsonl.gz', 'datasets/data/public_locked/gsm8k_test_locked.jsonl.gz']

ENTRY = r'''
import glob, os, shutil, subprocess, sys, tarfile
STAGES, SMOKE = {stages!r}, {smoke!r}

def sh(cmd):
    print('$', cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

sh('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader')
sh('pip uninstall -y -q torchvision torchaudio')
sh('pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126')
sh('pip install -q transformers==4.57.1 huggingface_hub==0.36.2 "accelerate>=1.0,<2" "datasets>=3,<5" safetensors scipy pandas pyyaml')
repo = '/kaggle/working/ATML-PA4'
os.makedirs(repo, exist_ok=True)
sh('find /kaggle/input -maxdepth 4 | head -40')
#kaggle may keep the uploaded tarball or unpack it into a folder -> accept either
tars = glob.glob('/kaggle/input/**/atml_pa4_code.tar.gz', recursive=True)
if tars:
    tarfile.open(tars[0]).extractall(repo)
else:
    src = os.path.dirname(os.path.dirname(glob.glob('/kaggle/input/**/task3_specdec/launch.py', recursive=True)[0]))
    shutil.copytree(src, repo, dirs_exist_ok=True)
    print('code copied from', src, flush=True)
sh(f'ls -la {{repo}}/datasets/data/public_locked')
#earlier stages' outputs (attached kernels) -> results/ and outputs/ restored into the repository copy
for prev in sorted(glob.glob('/kaggle/input/**/ATML-PA4', recursive=True)):
    for sub in ('results', 'outputs', 'smoke', 'datasets/data/prefix_banks'):
        if os.path.isdir(os.path.join(prev, sub)):
            shutil.copytree(os.path.join(prev, sub), os.path.join(repo, sub), dirs_exist_ok=True)
            print('restored', prev, sub, flush=True)
os.environ['HF_HOME'] = '/kaggle/tmp/hf'
os.chdir(repo)
try:
    sh(f'{{sys.executable}} -m task3_specdec.launch --stages {{" ".join(STAGES)}}' + (' --smoke' if SMOKE else ''))
finally:
    for d in glob.glob('**/merged', recursive=True):
        shutil.rmtree(d, ignore_errors=True)
'''


def kaggle(*args):
    cmd = ['kaggle', *args]
    print('$', ' '.join(cmd), flush=True)
    return subprocess.run(cmd, check=False, text=True, capture_output=True)


def upload(args):
    d = BUILD / 'dataset'
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    missing = [p for p in INCLUDE if not (ROOT / p).exists()]
    if missing:
        raise SystemExit(f'missing locally (fetch them first, e.g. modal volume get atml /pa4/<path>): {missing}')
    with tarfile.open(d / 'atml_pa4_code.tar.gz', 'w:gz') as tar:
        for p in INCLUDE:
            tar.add(ROOT / p, arcname=p, filter=lambda t: None if '__pycache__' in t.name else t)
    (d / 'dataset-metadata.json').write_text(json.dumps({'title': DATASET, 'id': f'{USER}/{DATASET}',
                                                         'licenses': [{'name': 'CC0-1.0'}]}))
    exists = kaggle('datasets', 'status', f'{USER}/{DATASET}').returncode == 0
    r = kaggle('datasets', 'version', '-p', str(d), '-m', args.message) if exists else kaggle('datasets', 'create', '-p', str(d))
    print(r.stdout, r.stderr)


def push(args):
    d = BUILD / 'kernels' / args.name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / 'entry.py').write_text(ENTRY.format(stages=args.stages, smoke=args.smoke))
    meta = {'id': f'{USER}/atml-pa4-{args.name}', 'title': f'atml-pa4-{args.name}', 'code_file': 'entry.py',
            'language': 'python', 'kernel_type': 'script', 'is_private': True, 'enable_gpu': True, 'enable_internet': True,
            'dataset_sources': [f'{USER}/{DATASET}'], 'kernel_sources': [f'{USER}/atml-pa4-{a}' for a in args.after],
            'competition_sources': [], 'model_sources': [], 'machine_shape': ACCELERATOR}
    (d / 'kernel-metadata.json').write_text(json.dumps(meta, indent=1))
    r = kaggle('kernels', 'push', '-p', str(d), '--accelerator', ACCELERATOR)
    print(r.stdout, r.stderr)


def status(args):
    r = kaggle('kernels', 'status', f'{USER}/atml-pa4-{args.name}')
    print(r.stdout, r.stderr)


def pull(args):
    out = ROOT / 'kaggle_out' / args.name
    out.mkdir(parents=True, exist_ok=True)
    r = kaggle('kernels', 'output', f'{USER}/atml-pa4-{args.name}', '-p', str(out), '-o')
    print(r.stdout[-2000:], r.stderr[-2000:])
    res = out / 'ATML-PA4' / 'results'
    if res.exists() and not args.no_merge:
        shutil.copytree(res, ROOT / 'results', dirs_exist_ok=True)
        print('results merged into', ROOT / 'results')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    u = sub.add_parser('upload')
    u.add_argument('-m', '--message', default='code update')
    p = sub.add_parser('push')
    p.add_argument('--name', required=True)
    p.add_argument('--stages', nargs='+', required=True)
    p.add_argument('--after', nargs='*', default=[])
    p.add_argument('--smoke', action='store_true')
    for name in ('status', 'pull'):
        s = sub.add_parser(name)
        s.add_argument('--name', required=True)
        if name == 'pull':
            s.add_argument('--no-merge', action='store_true')
    args = ap.parse_args()
    {'upload': upload, 'push': push, 'status': status, 'pull': pull}[args.cmd](args)


if __name__ == '__main__':
    main()
