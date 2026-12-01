"""Generate the two tested Kaggle Jupyter UI notebooks from one reproducible template.

User can attach this release ZIP as a Kaggle Dataset (Internet OFF for source),
or enable Internet and Git-clone the published V207 experimental branch.
Two files: MATD3 and MASAC; each offers independent/shared via a config cell.
"""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'reports/v207_release_notebooks'
# V60 source freeze forbids tracking .ipynb; generate notebooks as release artifacts outside git source.
BRANCH='experiment/v207-kaggle-u4-val100-vanilla-fp32-20261202'
REPO='https://github.com/truongdaoanhduy/uav_network.git'

def cell(kind,content):
    return {'cell_type':'markdown','id':hashlib.sha256((kind+content).encode()).hexdigest()[:8],'metadata':{},'source':content.splitlines(keepends=True)} if kind=='markdown' else {
      'cell_type':'code','id':hashlib.sha256((kind+content).encode()).hexdigest()[:8],'metadata':{},'execution_count':None,'outputs':[],
      'source':content.splitlines(keepends=True)}

def build(algorithm:str):
    if algorithm not in ('matd3','masac'):raise ValueError(algorithm)
    name=algorithm.upper()
    cells=[]
    cells.append(cell('markdown',f'''# UAV V207 — {name} BatchNorm ablation / Kaggle 2× T4 / FP32 / U4 / Val100

**Architectural ablation:** chọn `ACTOR_ARCH='batchnorm'` để bật BatchNorm ở actor hoặc `ACTOR_ARCH='vanilla'` làm đối chứng. Cấu hình chung: **20k episodes**.

**Cấu hình cố định:** `E=1024`, `B=2048`, `U=4`, `R=524288` FP32 toàn bộ Replay, `matmul_precision=highest` (không AMP/TF32), `H=1000`, `seed=44`, kịch bản V157. GPU0 = Warp, GPU1 = learner + Replay. `Val100` cố định trên cùng seeds cho các checkpoints; chỉ checkpoint tốt nhất được Test1000.

**Chọn `PARAM_VARIANT='independent'` hoặc `'shared'` trong ô cấu hình.** Mỗi notebook chạy **một biến thể tại một thời điểm**. Để so sánh 4 nhánh cho mỗi kiến trúc, dùng MATD3 notebook hai lượt và MASAC notebook hai lượt, giữ seed=44 và cấu hình giống nhau. Không chạy hai notebook đồng thời trên cùng 2 T4.

**Thứ tự:** bật accelerator `GPU T4 ×2` ở Kaggle, bật Internet để tải thư viện (hoặc cung cấp wheel offline), tải ZIP V207 vào Kaggle Dataset nếu không muốn Git clone, rồi Run all. Mặc định `RUN_MODE='preflight'` chỉ kiểm tra nguồn/GPU/VRAM, không tốn training dài. Đổi sang `smoke` để chạy 240 vector steps; sau đó chủ động đổi `train` để thực sự train; BN có thể vẫn bão hòa một phần dù Val100 step200 tăng.

**Cảnh báo khoa học:** U4 **không bảo đảm tránh MATD3 tanh saturation**; V204/V207 trên RTX3060 đã tái hiện lỗi ở step200. Chế độ `smoke` báo `policy_collapse_risk_detected` nếu phát hiện. Để chạy full 11k/20k mặc dù có rủi ro, bạn phải bật `ACKNOWLEDGE_COLLAPSE_RISK=True` và cung cấp Kaggle Secrets `WANDB_API_KEY` và `HF_TOKEN`. V207 **BatchNorm chỉ ở actor hidden layers**: Linear→BatchNorm1d→ReLU; critic và Bellman losses giữ nguyên. Khi chọn vanilla, không có BN. Không coi BN là baseline canonical.
'''))
    cells.append(cell('code',f'''# === Cấu hình Kaggle UI: bạn chỉ cần sửa các giá trị dưới đây ===
ALGORITHM = {algorithm!r}   # frozen: notebook này chỉ chạy {name}
PARAM_VARIANT = 'independent'     # chọn 'independent' hoặc 'shared'
ACTOR_ARCH = 'batchnorm'          # 'batchnorm' EXPeriment hoặc 'vanilla' control
RUN_MODE = 'preflight'            # 'preflight' | 'smoke' | 'train' | 'plan'
EPISODES = 20000                 # 20.000 episodes theo yêu cầu; smoke/preflight trước
ACKNOWLEDGE_COLLAPSE_RISK = False  # đặt True nếu cố tình chạy full vanilla còn rủi ro collapse
SOURCE_ZIP = ''                   # tùy chọn: đường dẫn /kaggle/input/.../V207_...zip
# E=1024, B=2048, U=4, R=524288, Val100 và FP32 highest cố định trong V207.
assert PARAM_VARIANT in ('independent','shared')
assert ACTOR_ARCH in ('batchnorm','vanilla')
assert RUN_MODE in ('preflight','smoke','train','plan')
assert EPISODES in (11000,20000)
if RUN_MODE=='train' and not ACKNOWLEDGE_COLLAPSE_RISK:
    raise ValueError('Chạy train dài cần chủ động ACKNOWLEDGE_COLLAPSE_RISK=True; U4 chưa sửa được actor saturation.')
print('Selection:',ALGORITHM,PARAM_VARIANT,ACTOR_ARCH,RUN_MODE,'episodes',EPISODES)
'''))
    cells.append(cell('markdown','''## Kiểm tra GPU 2× T4 trước khi cài đặt / training

Kaggle GPU giới hạn theo từng GPU; 2×16 GiB **không phải** một khối 32 GiB chung. GPU1 cần khoảng 7.36 GiB cho Replay FP32 cộng reserve 4 GiB cho learner. Nếu có ít hơn 2 GPU hoặc GPU1 không đủ VRAM, dừng và không chạy.
'''))
    cells.append(cell('code','''import subprocess,sys
import torch
print('Python',sys.version.split()[0], 'PyTorch',torch.__version__)
print('CUDA available:',torch.cuda.is_available(),'GPU count:',torch.cuda.device_count())
if torch.cuda.device_count()!=2:
    raise RuntimeError('Hãy chọn Kaggle Accelerator = GPU T4 x2 trước khi chạy notebook.')
for gpu in range(2):
    props=torch.cuda.get_device_properties(gpu)
    free,total=torch.cuda.mem_get_info(gpu)
    print(f'GPU{gpu}: {props.name}, total {total/2**30:.2f} GiB, free {free/2**30:.2f} GiB')
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32=False
print('FP32 highest, TF32 allowed:',torch.backends.cuda.matmul.allow_tf32)
subprocess.run(['nvidia-smi'],check=True)
'''))
    setup=f'''from pathlib import Path
import os,sys,zipfile,subprocess,shutil
WORK=Path('/kaggle/working/v207_source')
WORK.mkdir(parents=True,exist_ok=True)
SOURCE=None
# Ưu tiên đọc ZIP source đã attach vào Kaggle Dataset (không yêu cầu GitHub Internet).
candidates = [Path(SOURCE_ZIP)] if SOURCE_ZIP else list(Path('/kaggle/input').rglob('V207_*FULL_SOURCE*.zip'))
for zp in candidates:
    if not zp.is_file():continue
    with zipfile.ZipFile(zp) as archive:
        if archive.testzip() is not None:raise RuntimeError('ZIP source corrupt: '+str(zp))
        for name in archive.namelist():
            relative=Path(name)
            if relative.is_absolute() or '..' in relative.parts:
                raise RuntimeError('Unsafe ZIP path: '+name)
        archive.extractall(WORK)
    dirs=list(WORK.rglob('FULL_SOURCE_V207/scripts/gpu/v207_run_job.py'))
    if dirs:
        SOURCE=dirs[0].parents[2]
        print('Loaded full source from Kaggle Dataset ZIP:',zp)
        break
if SOURCE is None:
    SOURCE=WORK/'repository'
    if not (SOURCE/'scripts/gpu/v207_run_job.py').exists():
        subprocess.run(['git','clone','--depth','1','--branch',{BRANCH!r},{REPO!r},str(SOURCE)],check=True)
    print('Loaded source from GitHub branch:',{BRANCH!r})
assert (SOURCE/'scripts/gpu/v207_run_job.py').is_file(), SOURCE
sys.path.insert(0,str(SOURCE))
sys.path.insert(0,str(SOURCE/'research/zhang_xue/src'))
from scripts.gpu.v207_run_job import check_source
assert check_source()
print('Verified frozen V157 scenario+canonical algorithm SHA256 in',SOURCE)
'''
    cells.append(cell('code',setup))
    cells.append(cell('markdown','''## Cài dependency chuẩn source

Cài PyTorch từ Kaggle như sẵn có; chỉ cài Warp và packages của source. Nếu Internet tắt, hãy chuẩn bị wheels phù hợp qua Kaggle Dataset; không tự chuyển thuật toán sang CPU/FP16. Có thể mất vài phút ở phiên mới do tải thư viện, không phải training benchmark.
'''))
    cells.append(cell('code','''if RUN_MODE in ('smoke','train'):
    import subprocess,sys
    command=[sys.executable,'-m','pip','install','-q','-r',str(SOURCE/'requirements.txt')]
    print('Installing project runtime from frozen requirements.txt ...')
    subprocess.run(command,cwd=str(SOURCE),check=True)
else:
    print('Preflight/plan skips heavy installation; smoke/train installs requirements.txt.')
'''))
    cells.append(cell('markdown','''## Chạy kiểm tra / smoke / full train

- `preflight`: kiểm tra Replay VRAM GPU1, FP32 và sha, không train
- `smoke`: chạy tối đa **240 vector steps**, warmup thật, optimizer thật, lưu checkpoint bước 200 và kiểm tra actor saturation; **không** có Val100 vì chưa kết thúc horizon
- `train`: chạy đủ 11k/20k episodes, lưu tracking, rồi **Val100/Checkpoint best/Test1000**; yêu cầu xác nhận rủi ro và 2 Kaggle Secrets.

Notebook không tự chạy bốn nhánh; hãy thay `PARAM_VARIANT` thủ công để so Independent với Shared.
'''))
    cells.append(cell('code','''import os,subprocess,sys,datetime,json
from pathlib import Path
if RUN_MODE=='train':
    # Never embed tokens or passwords into notebook/source archives.
    try:
        from kaggle_secrets import UserSecretsClient
        secrets=UserSecretsClient()
        os.environ['WANDB_API_KEY']=secrets.get_secret('WANDB_API_KEY')
        os.environ['HF_TOKEN']=secrets.get_secret('HF_TOKEN')
    except Exception as error:
        raise RuntimeError('Hãy thêm WANDB_API_KEY và HF_TOKEN vào Kaggle Secrets trước khi chạy train.') from error
run_id=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
RUN_OUTPUT=Path('/kaggle/working/v207_outputs')/f'{ALGORITHM}_{PARAM_VARIANT}_{ACTOR_ARCH}_{RUN_MODE}_{run_id}'
args=[sys.executable,str(SOURCE/'scripts/gpu/v207_run_job.py'),
      '--hardware','kaggle_2xt4','--algorithm',ALGORITHM,
      '--variant',PARAM_VARIANT,'--actor-architecture',ACTOR_ARCH,'--episodes',str(EPISODES),
      '--mode',RUN_MODE,'--output-dir',str(RUN_OUTPUT)]
if RUN_MODE=='train' and ACKNOWLEDGE_COLLAPSE_RISK:
    args.append('--acknowledge-collapse-risk')
print('Running:', ' '.join(args))
start=datetime.datetime.now(datetime.timezone.utc)
completed=subprocess.run(args,cwd=str(SOURCE),env=os.environ.copy())
print('Exit:',completed.returncode,'elapsed',datetime.datetime.now(datetime.timezone.utc)-start)
if completed.returncode!=0:
    raise RuntimeError('Failed. Check v207_outputs/.../bounded_smoke_console.log or full_train_console.log. No success claimed.')
'''))
    cells.append(cell('code','''import json
import hashlib
from pathlib import Path
reports=sorted(RUN_OUTPUT.rglob('v207_job_summary.json'))
if reports:
    report=json.loads(reports[-1].read_text())
    print('STATUS:',report['status'])
    print('FP32 replay and budget:',report.get('plan'))
    if 'actor_saturation_step200' in report:
        s=report['actor_saturation_step200']
        print('Real V157 Warp initial observations:',s['sampled_coordinates'],
              'tanh saturated fraction:',s['action_abs_gt_099'],
              'mean derivative:',s['tanh_derivative_mean'])
        if (s.get('v207_partial_saturation_warning') or s['action_abs_gt_099']>=.1):
            print('WARNING: partial or severe action tanh saturation. This does NOT prove the BN fix.')
else:
    print('No summary yet. Inspect',RUN_OUTPUT)
print('All local results are under:',RUN_OUTPUT)
'''))
    cells.append(cell('markdown','''## Giữ lại kết quả / So sánh

Notebook lưu output vào `/kaggle/working/v207_outputs/`. Nếu chọn `train`, W&B là bảng điều khiển, Hugging Face dataset là nơi lưu raw logs khi credentials hợp lệ. Lưu ý: trên Kaggle session tối đa 12 giờ; GPU quota thực tế thay đổi theo tài khoản/tải hệ thống. **Không để 2 notebook full training chạy đồng thời** vì cả hai đều cần GPU0 và GPU1.

Kết quả `smoke` dù PASS nghĩa là đường chạy hoạt động, **không phải hội tụ**. Để thử seed44 một lần là đủ cho giai đoạn vận hành; không được suy ra ý nghĩa thống kê cho paper.
'''))
    notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
              'language_info':{'name':'python'},'v207_algorithm':algorithm},'nbformat':4,'nbformat_minor':5}
    return notebook

def main(argv=None):
 import argparse
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--output-dir',type=Path,default=DEST)
 args=ap.parse_args(argv)
 output_dir=args.output_dir
 output_dir.mkdir(parents=True,exist_ok=True)
 for algo in ('matd3','masac'):
  name=f'V207_KAGGLE_UI_{algo.upper()}_T4X2_U4_FP32_VAL100.ipynb'
  out=output_dir/name
  out.write_text(json.dumps(build(algo),ensure_ascii=False,indent=1)+'\n')
  try:
   import nbformat
   nb=nbformat.read(out,as_version=4)
   nbformat.validate(nb)
  except ImportError:
   print('nbformat not installed; Python standard json generated')
  print('NOTEBOOK',out,'cells',len(build(algo)['cells']))
if __name__=='__main__':main()
