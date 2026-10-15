"""One explicit recovery epoch, preserving every accepted record and old failure."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

from .curriculum import build_lock, load_recipe, retry_budget_used, run_curriculum
from .models import digest, now
from .quality import atomic_json


def recover(source, recipe_path, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Use separate sibling build directories')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Recovery output must be empty')
    with build_lock(source):
        read = lambda p: json.loads(p.read_text())
        manifest = read(source/'manifest.json')
        old = read(source/'state.json')
        if manifest['status'] == 'complete' or not manifest['gaps']:
            raise ValueError('Nothing to recover')
        for name, expected in manifest['files'].items():
            if digest((source/name).read_bytes()) != expected:
                raise ValueError('Source build changed or was not cleanly saved: '+name)
        previous = read(source/'recipe.json')
        recipe = load_recipe(recipe_path)
        if previous['generation'].get('retry_budget_epoch',0) != 0 or recipe['generation'].get('retry_budget_epoch') != 1:
            raise ValueError('Only the original 0 -> explicit repair 1 transition is allowed')
        original_policy, new_policy = deepcopy(previous), deepcopy(recipe)
        original_policy['generation'].pop('retry_budget_epoch',None)
        new_policy['generation'].pop('retry_budget_epoch',None)
        if original_policy != new_policy:
            raise ValueError('Recovery cannot change evidence, quotas, teacher or quality rules')
        maximum = 1 + previous['generation']['max_retries_per_slot']
        for gap in manifest['gaps']:
            attempts = old['attempts'].get(gap['slot_id'],[])
            if any(a['status']=='running' for a in attempts) or retry_budget_used(attempts,0) < maximum:
                raise ValueError('Resume the original build before opening a repair epoch')
        run_curriculum(recipe_path, output, plan_only=True)
        fresh = read(output/'state.json')
        if fresh['builder_sha256'] != old['builder_sha256']:
            raise ValueError('Recovery requires the same reviewed builder code')
        if read(source/'plan.json') != read(output/'plan.json'):
            raise ValueError('Recovery changed the allocated scenes')
        if read(source/'input_snapshot.json') != read(output/'input_snapshot.json'):
            raise ValueError('Recovery changed the frozen sources')
        fresh['accepted'] = deepcopy(old['accepted'])
        fresh['attempts'] = deepcopy(old['attempts'])
        if old.get('migration'):
            fresh['migration'] = deepcopy(old['migration'])
        fresh['recovery'] = {'at':now(),'source_directory':str(source),
            'source_build_hash':old['build_hash'],'source_state_sha256':digest((source/'state.json').read_bytes()),
            'source_manifest_sha256':digest((source/'manifest.json').read_bytes()),
            'accepted_records_sha256':digest(old['accepted']), 'unchanged_accepted_count':len(old['accepted']),
            'policy_changes':{'retry_budget_epoch':[0,1]},'review_thresholds_unchanged':True}
        atomic_json(output/'state.json',fresh)
        if (source/'teacher_cache').exists():
            shutil.copytree(source/'teacher_cache',output/'teacher_cache')
        result = run_curriculum(recipe_path, output, plan_only=True)
        return {'initialized':True,'accepted_preserved':len(old['accepted']),
                'remaining':len(result['gaps']),'output':str(output),'training_ready':False}
