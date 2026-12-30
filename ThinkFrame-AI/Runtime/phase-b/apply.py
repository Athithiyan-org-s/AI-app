"""Guarded additive local patch installer. No configuration or database writes."""
import argparse, datetime, hashlib, json, shutil, sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--backup',required=True);p.add_argument('--apply',action='store_true');a=p.parse_args()
root=Path(a.repo).resolve(); source=Path(__file__).resolve().parent
manifest=json.loads((source/'manifest.json').read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
if not (root/'package.json').is_file() or not (root/'supabase/migrations').is_dir(): sys.exit('Not the expected repository root.')
problems=[]
for rel,m in manifest.items():
 target=root/rel; patch=source/'payload'/rel
 if not patch.is_file() or sha(patch)!=m['after']: problems.append(rel+' (package checksum mismatch)');continue
 if target.resolve()!=root.joinpath(*Path(rel).parts).resolve() or not target.resolve().is_relative_to(root): problems.append(rel+' (invalid destination)');continue
 if m['before'] is not None:
  if not target.is_file() or sha(target)!=m['before']: problems.append(rel+' (source changed or missing)')
 elif target.exists(): problems.append(rel+' (new path already exists)')
if problems: sys.exit('No files changed. Check:\n  '+'\n  '.join(problems))
print('Verified all source and package checksums.')
for rel,m in manifest.items(): print(('Modify ' if m['before'] else 'Add    ')+rel)
if not a.apply: sys.exit('Dry run only. No files changed.')
backup=Path(a.backup).resolve()/('tfm-node-phase-b-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
backup.mkdir(parents=True,exist_ok=False)
for rel,m in manifest.items():
 if m['before']:
  path=backup/rel;path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/rel,path)
(backup/'manifest.json').write_text(json.dumps(manifest,indent=2))
written=[]
try:
 for rel,m in manifest.items():
  target=root/rel;target.parent.mkdir(parents=True,exist_ok=True);written.append(rel);shutil.copyfile(source/'payload'/rel,target)
  if sha(target)!=m['after']: raise RuntimeError('Write verification failed: '+rel)
except Exception:
 for rel in reversed(written):
  target=root/rel
  if manifest[rel]['before']: shutil.copy2(backup/rel,target)
  elif target.exists(): target.unlink()
 raise
print('Original files saved to:',backup)
print('Phase B source installed. No database, env, Git or deployment changes.')
print('Run connector tests and isolated SQL test BEFORE enabling the pilot.')
