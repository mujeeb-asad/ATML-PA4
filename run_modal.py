# modal runner for pa4, one runner for every task (same layout as pa3)
#
# the repo code (with the datasets submodule) is baked into the image, and the things that must survive between runs
# (the prepared public data, the revision lock, prefix banks, outputs, results, the hugging face cache) live on the
# same 'atml' volume pa0 to pa3 used, under /pa4
#
# first, once -> the supplied data, prepared by the staff script on a cpu container (c4 streaming, wikitext, hellaswag,
# gsm8k, qwen tokenisation). it pins every hugging face commit into datasets/data/local_source_revisions.json:
#     modal run --detach run_modal.py --cpu --cmd "python datasets/scripts/setup_data.py --public"
#
# smoke test, real model, a few calibration sequences / windows / examples, results under /pa4/smoke:
#     modal run --detach run_modal.py --task task1 --smoke
#
# the real run, detached (the container keeps running on modal's side and the results land in the volume):
#     modal run --detach run_modal.py --task task1
#
# one script on its own (every script skips work already on the volume), e.g. conditions in parallel containers,
# then the task notebook to fill in everything else:
#     modal run --detach run_modal.py --cmd "python -m task1_compression.run_condition --condition p1_s50"
#
# task 2, real run, its parts in parallel l4 containers and then the notebook (see task2_parallel):
#     modal run --detach run_modal.py --task task2 --parallel
# task 1 the same way, selection frozen first, then one l4 per condition (see task1_parallel):
#     modal run --detach run_modal.py --task task1 --parallel
#
# watch a detached run:   modal app logs atml-pa4
# pull the results back:  modal volume get atml /pa4/results ./

import subprocess
from pathlib import Path

import modal

APP_NAME = 'atml-pa4'
VOLUME_NAME = 'atml' #same volume as pa0 to pa3, everything here stays under /pa4 so the assignments do not mix
VOLUME_PATH = '/mnt/atml'
REMOTE_STORE = f'{VOLUME_PATH}/pa4' #persistent side, on the volume
REMOTE_REPO = '/root/pa4' #code side, baked into the image

#one fixed gpu type per task for every reported run, so latency, peak memory and compression time are comparable
#within the task (separate containers are fine, they get the same card type). task 1 -> l4 (ada, 24 gb), the cheapest
#card that holds the work ($0.80/h vs $1.95/h for the l40s on modal's 2026 list). measured task 1 peaks at 32 / 128
#scoring batches were 26.0 / 27.6 gb, so configs/task1.yaml halves them (16 / 64) to fit 24 gb; the wanda (9.3 gb)
#and awq (6.8 gb) passes fit unchanged. the sensitivity probes already on the volume ran on an l40s (deviations.md)
GPU = 'L4'
TASK_GPUS = {'task1': 'L4', 'task2': 'L4'} #task 2 (all three parts) on l4s as well
#4 cores / 16 gib -> the largest host-memory need is the cpu snapshot of the 1.5b fp16 model used to restore weights
#between candidates (~3.1 gb) plus loading the checkpoint, and no step is cpu-bound. half the 8 / 32 pa3 used, which
#cost almost as much per hour as the l4 itself
CPU_CORES = 4.0
MEMORY_MB = 16384
TIMEOUT_SECONDS = 24 * 60 * 60 #modal's maximum

#directories created on the volume and linked into the repo copy, so the scripts' relative paths transparently read
#and write the volume. the revision lock is a single file, linked the same way
PERSISTENT_DIRS = ['datasets/data/public_locked', 'datasets/data/prefix_banks', 'data/task2', 'outputs', 'results']
PERSISTENT_FILES = ['datasets/data/local_source_revisions.json']
VARIANT_DIRS = ['smoke'] #where the smoke runs write, see make_variant_config

LOCAL_REPO = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version='3.11') #the python version pa0 to pa3 ran on
    #cuda 12.8 builds from the pytorch index, kept separate from the pypi packages below
    .pip_install('torch==2.8.0', index_url='https://download.pytorch.org/whl/cu128')
    .pip_install_from_requirements(str(LOCAL_REPO / 'requirements.txt'))
    .pip_install('papermill==2.7.0', 'ipykernel')
    #model and dataset downloads land on the volume instead of the container disk, so they happen once.
    #expandable segments -> the caching allocator grows blocks instead of keeping one per tensor shape
    .env({'HF_HOME': f'{REMOTE_STORE}/hf_cache', 'TOKENIZERS_PARALLELISM': 'false',
          'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})
    #copy=True bakes the code into the image, so a detached run does not depend on the laptop staying up
    .add_local_dir(
        LOCAL_REPO, remote_path=REMOTE_REPO, copy=True,
        ignore=[*PERSISTENT_DIRS, *PERSISTENT_FILES, *VARIANT_DIRS, '.git', 'datasets/.git', '**/__pycache__',
                '**/.ipynb_checkpoints', '*_executed.ipynb', 'kaggle_build', 'kaggle_out'],
    )
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=image)

#each task is a thin notebook that runs the task's scripts in order and then builds its tables and figures.
#papermill executes it top to bottom, and the executed copy is kept next to the results as the record of the run
TASK_NOTEBOOKS = {'task1': 'task1_compression/task1.ipynb', 'task2': 'task2_attention/task2.ipynb'}
TASK_CONFIGS = {'task1': 'configs/task1.yaml', 'task2': 'configs/task2.yaml'}
OUTPUT_KEYS = {'task1': ['results_dir'], 'task2': ['results_dir', 'outputs_dir', 'data_dir']} #config keys that hold a location the run writes, moved under /pa4/smoke

#smoke sizes -> real model and real pipeline, 8 calibration / 4 development sequences, a few windows and examples,
#a 3-point awq grid and one lambda, so every code path (probes, selection, all 18 conditions) runs end to end
SMOKE_OVERRIDES = {
    'task1': {'limit_calibration': 8, 'limit_development': 4, 'limit_windows': 6, 'limit_hellaswag': 16,
              'latency_warmup': 1, 'latency_reps': 2, 'awq_grid': [0.0, 0.5, 1.0], 'bootstrap_resamples': 200,
              'p3': {'targets': [0.50, 0.75], 'bounds': [0.10, 0.85], 'measures': ['block_influence', 'isolated_loss'],
                     'rules': {'linear': [0.08], 'temperature': [2]}, 'design': 'sequential', 'owl_m_diagnostic': [3, 5, 7, 10]}},
    #task 2 -> two lengths in part a, 60 updates and one seed per mqar run (every architecture), two lengths in the
    #sweep, two retrieval prompts and the 2,048 context in the kv benchmark
    'task2': {'a_lengths': [256, 512], 'a_tile_check_length': 256, 'a_edge_length': 128, 'a_warmup': 1, 'a_reps': 2,
              'mqar': {'updates': 60, 'warmup': 10, 'checkpoints': [30, 60], 'log_every': 10}, 'seeds': [6304],
              'sweep': {'lengths': [256, 1024], 'warmup': 1, 'reps': 2}, 'kv_limit': 2, 'kv_bench_lengths': [2048],
              'kv_bench_warmup': 1, 'kv_bench_reps': 2, 'bootstrap_resamples': 200,
              'b3': {'switch_candidates': [20, 40]}}, #b3 switches inside the 60 smoke updates
}


def link_persistent():
    #repo/results -> volume/pa4/results and so on
    for name in PERSISTENT_DIRS + VARIANT_DIRS:
        target = Path(REMOTE_STORE) / name
        target.mkdir(parents=True, exist_ok=True)
        link = Path(REMOTE_REPO) / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            if link.exists():
                subprocess.run(['rm', '-rf', str(link)], check=True)
            link.symlink_to(target)
    for name in PERSISTENT_FILES:
        #may not exist yet -> setup_data.py writes through the dangling link and creates it on the volume
        target = Path(REMOTE_STORE) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        link = Path(REMOTE_REPO) / name
        if not link.is_symlink():
            link.unlink(missing_ok=True)
            link.symlink_to(target)


def make_variant_config(task, config):
    #a copy of the task config with the smoke overrides and every output location moved under /pa4/smoke, so a smoke
    #run can never be mistaken for, or skip over, a spec result
    import sys
    import yaml
    sys.path.insert(0, REMOTE_REPO)
    from common.utils import load_yaml

    cfg = load_yaml(config)
    for key, value in SMOKE_OVERRIDES[task].items():
        #nested blocks (task 2's mqar / sweep) are merged one level deep, so an override names only what it changes
        cfg[key] = {**cfg[key], **value} if isinstance(value, dict) and isinstance(cfg.get(key), dict) else value
    for key in OUTPUT_KEYS[task]:
        cfg[key] = f'smoke/{cfg[key]}'
    path = Path(REMOTE_STORE) / 'smoke' / Path(config).name
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return str(path), [Path(REMOTE_REPO) / cfg[key] for key in OUTPUT_KEYS[task]]


@app.function(gpu=GPU, cpu=CPU_CORES, memory=MEMORY_MB, timeout=TIMEOUT_SECONDS, volumes={VOLUME_PATH: volume})
def run(task, smoke):
    import shutil

    volume.reload() #picks up whatever earlier runs left on the volume
    link_persistent()
    subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader', shell=True)

    import logging
    import papermill

    #papermill reports each cell's output through python logging, without this nothing reaches the modal logs
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    config, variant, executed = TASK_CONFIGS[task], 'spec', f'{REMOTE_STORE}/results/{task}_executed.ipynb'
    if smoke:
        config, written = make_variant_config(task, config)
        variant, executed = 'smoke', f'{REMOTE_STORE}/smoke/results/{task}_executed.ipynb'
        #a smoke test always starts clean, otherwise the skip-if-already-done checks would hide the code under test
        for path in written:
            shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)
    Path(executed).parent.mkdir(parents=True, exist_ok=True)
    print(f'running {task} ({variant}) with {config}')

    try:
        papermill.execute_notebook(
            f'{REMOTE_REPO}/{TASK_NOTEBOOKS[task]}', executed,
            parameters={'CONFIG': config},
            cwd=REMOTE_REPO, #the scripts resolve configs/, datasets/, results/ from the repo root
            kernel_name='python3',
            progress_bar=False,
            log_output=True, #every cell's output goes to the modal logs, so a detached run can still be followed
        )
    finally:
        #committed even when a cell raises, so the partially executed notebook and whatever results exist are kept
        volume.commit()
        print(f'results committed under {REMOTE_STORE}')


def run_command(command):
    volume.reload()
    link_persistent()
    try:
        subprocess.run(command, shell=True, cwd=REMOTE_REPO, check=True)
    finally:
        volume.commit()


@app.function(gpu=GPU, cpu=CPU_CORES, memory=MEMORY_MB, timeout=TIMEOUT_SECONDS, volumes={VOLUME_PATH: volume})
def shell(command):
    #runs one command inside the same environment and on the same card as the task runs
    run_command(command)


@app.function(cpu=CPU_CORES, memory=MEMORY_MB, timeout=TIMEOUT_SECONDS, volumes={VOLUME_PATH: volume})
def cpu_shell(command):
    #the same environment without a gpu, for downloads and other cpu-only work (billed for cores and memory only)
    run_command(command)


#task 2 fanned out over separate l4 containers (same card type, so timings stay comparable across them). every script
#writes its own files and skips work already on the volume, so the containers never touch each other's output
#  part a + the mqar resource sweep | part c + the kv benchmark | mqar data prepare, then one container per seed
#then the task notebook on one more l4 -> its script calls find everything done and it only builds tables and figures
def task2_jobs(config):
    py = lambda m, extra='': f'python -m task2_attention.{m} --config {config} {extra}'.strip()
    import sys
    sys.path.insert(0, REMOTE_REPO)
    from common.utils import load_yaml
    cfg = load_yaml(config)
    independent = {'part_a + sweep': f"{py('part_a')} && {py('mqar_resources')}",
                   'part_c + kv_bench': f"{py('part_c')} && {py('kv_bench')}"}
    seeds = {f'mqar seed {s}': ' && '.join(py('train_mqar', f'--run {r} --seed {s}') for r in cfg['runs']) for s in cfg['seeds']}
    return independent, py('train_mqar', '--prepare'), seeds


@app.function(cpu=1.0, memory=2048, timeout=TIMEOUT_SECONDS, volumes={VOLUME_PATH: volume})
def task2_parallel():
    volume.reload()
    link_persistent()
    independent, prepare, seeds = task2_jobs(TASK_CONFIGS['task2'])
    gpu_shell = shell.with_options(gpu=TASK_GPUS['task2'])
    calls = {name: gpu_shell.spawn(cmd) for name, cmd in independent.items()}
    #the training streams must be on the volume before any seed container starts
    gpu_shell.remote(prepare)
    calls.update({name: gpu_shell.spawn(cmd) for name, cmd in seeds.items()})
    failed = []
    for name, call in calls.items():
        try:
            call.get()
            print(f'[task2] {name} done', flush=True)
        except Exception as error: #one failed container must not cancel the others
            failed.append(name)
            print(f'[task2] {name} FAILED: {error!r}', flush=True)
    if failed:
        print(f'[task2] not building tables, failed: {failed}', flush=True)
        return
    run.with_options(gpu=TASK_GPUS['task2']).remote('task2', False)
    print('[task2] all parts and the notebook done', flush=True)


#b3 (task 2 intervention) on one l4 -> baseline dilated_k16 runs (already on the volume for the real run, so skipped),
#then task2_attention/b3.py (plan, development-only candidates, selection, test of the selected switch, comparison),
#then the task 2 tables. --smoke runs the same chain at the smoke sizes (one seed, 60 updates) under /pa4/smoke:
#    modal run --detach run_modal.py --b3 --smoke
#    modal run --detach run_modal.py --b3
@app.function(gpu=TASK_GPUS['task2'], cpu=CPU_CORES, memory=MEMORY_MB, timeout=TIMEOUT_SECONDS, volumes={VOLUME_PATH: volume})
def b3_intervention(smoke):
    import shutil
    import sys
    volume.reload()
    link_persistent()
    config = TASK_CONFIGS['task2']
    if smoke:
        config, written = make_variant_config('task2', config)
        for path in written: #a smoke test always starts clean
            shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)
    sys.path.insert(0, REMOTE_REPO)
    from common.utils import load_yaml
    cfg = load_yaml(config)
    py = lambda m, extra='': f'python -m task2_attention.{m} --config {config} {extra}'.strip()
    base = [py('train_mqar', f"--run {cfg['b3']['baseline']} --seed {s}") for s in cfg['seeds']]
    run_command(' && '.join([py('train_mqar', '--prepare'), *base, py('b3'), py('analysis')]))


#task 1 fanned out the same way. the selection is frozen first (sensitivity and select_alloc find their work on the
#volume and only write selected.json), and only then does any container touch a held-out split -> one l4 container per
#condition (same card type, so latencies stay comparable), then the notebook on one more l4 for the tables and figures
@app.function(cpu=1.0, memory=2048, timeout=TIMEOUT_SECONDS, volumes={VOLUME_PATH: volume})
def task1_parallel():
    volume.reload()
    link_persistent()
    import sys
    sys.path.insert(0, REMOTE_REPO)
    from common.utils import load_yaml
    config = TASK_CONFIGS['task1']
    py = lambda m, extra='': f'python -m task1_compression.{m} --config {config} {extra}'.strip()
    gpu_shell = shell.with_options(gpu=TASK_GPUS['task1'])
    gpu_shell.remote(f"{py('sensitivity')} && {py('select_alloc')} && test -f results/task1_compression/selection/selected.json")
    print('[task1] selection frozen', flush=True)
    calls = {c: gpu_shell.spawn(py('run_condition', f'--condition {c}')) for c in load_yaml(config)['conditions']}
    failed = []
    for name, call in calls.items():
        try:
            call.get()
            print(f'[task1] {name} done', flush=True)
        except Exception as error: #one failed container must not cancel the others
            failed.append(name)
            print(f'[task1] {name} FAILED: {error!r}', flush=True)
    if failed:
        print(f'[task1] not building tables, failed: {failed}', flush=True)
        return
    run.with_options(gpu=TASK_GPUS['task1']).remote('task1', False)
    print('[task1] all conditions and the notebook done', flush=True)


def wait(call):
    #spawned calls are waited on -> the logs still stream to the terminal, but a dropped connection between the laptop
    #and modal only ends the wait. errors raised inside the run itself still come through call.get()
    try:
        call.get()
    except (modal.exception.ConnectionError, TimeoutError) as error:
        print(f'lost the connection to modal ({error!r}). with --detach the run carries on, follow it with '
              f'modal app logs {APP_NAME}')


@app.local_entrypoint()
def main(task: str = 'task1', smoke: bool = False, cmd: str = '', cpu: bool = False, gpu: str = '', parallel: bool = False,
         b3: bool = False):
    if b3:
        wait(b3_intervention.spawn(smoke))
        return
    if parallel and not smoke:
        wait({'task1': task1_parallel, 'task2': task2_parallel}[task].spawn())
        return
    if cmd:
        #--gpu overrides the card for a single command (e.g. a task's own card), otherwise the default GPU
        fn = cpu_shell if cpu else (shell.with_options(gpu=gpu) if gpu else shell)
        wait(fn.spawn(cmd))
        return
    wait(run.with_options(gpu=TASK_GPUS.get(task, GPU)).spawn(task, smoke))
