import argparse, os, sys, subprocess, json, hashlib, itertools
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('project',type=Path); p.add_argument('--execute',action='store_true'); p.add_argument('--pilot',action='store_true'); a=p.parse_args(); root=a.project.resolve(); out=root/'data'/'factorial_v1'; seeds=[31001] if a.pilot else list(range(31001,31011)); jobs=[]
for topic,seed,mode,d in itertools.product(['localbiz','LocalElections'],seeds,['Generic','Generative'],[0,1]):
 label=f'{topic}_{seed}_{mode}_D{d}'; jobs.append(dict(label=label,LSD_DATA_TITLE=topic,LSD_RANDOM_SEED=str(seed),LSD_MESSAGE_MODE=mode,LSD_DISSENT=str(d),LSD_AGENT_NUM='50',LSD_SEED_SIZE='5',LSD_PERIOD_NUM='10',LSD_RUN_NUM='1',LSD_NUM_PARTICLES='100',LSD_OBSERVER='semantic',LSD_BEHAVIOR_MECHANISM='B0',LSD_CANONICAL_LOGS='1',LSD_OUTPUT_ROOT=str(out/label)))
if not a.execute: print(json.dumps(jobs,indent=2)); sys.exit()
for k in ['LSD_MODEL','LSD_BASE_URL','LSD_API_KEY']:
 if not os.environ.get(k): sys.exit(f'Missing {k}')
if not (root/'run_simulator.py').is_file(): sys.exit('Missing original run_simulator.py')
if 'LSD_MESSAGE_MODE' not in (root/'source/scenario.py').read_text(encoding='utf-8'): sys.exit('Apply prepare.py first')
out.mkdir(parents=True,exist_ok=True)
for job in jobs:
 folder=Path(job['LSD_OUTPUT_ROOT']); folder.mkdir(parents=True,exist_ok=False)
 hashes={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (root/'source').glob('*.py')}; hashes['run_simulator.py']=hashlib.sha256((root/'run_simulator.py').read_bytes()).hexdigest()
 (folder/'planned.json').write_text(json.dumps(dict(job=job,model=os.environ['LSD_MODEL'],source_sha256=hashes),indent=2))
 env=dict(os.environ,**{k:v for k,v in job.items() if k!='label'},PYTHONHASHSEED='0')
 with (folder/'run.log').open('w') as log: subprocess.run([sys.executable,'run_simulator.py'],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 manifests=list(folder.rglob('runtime_manifest.json'))
 if len(manifests)!=1: sys.exit(f'{job["label"]}: expected one runtime manifest')
 m=json.loads(manifests[0].read_text()); expected={'scenario_type':job['LSD_MESSAGE_MODE'],'reject_expression_probability':float(job['LSD_DISSENT']),'random_seed_effective':int(job['LSD_RANDOM_SEED']),'agent_num_actual':50,'seed_count_actual':5,'periods_completed':10}
 for k,v in expected.items():
  if m.get(k)!=v: sys.exit(f'{job["label"]}: mismatch {k}')
