"""Explicit, narrowly scoped migration to same-event deepening; never edit history."""
from copy import deepcopy
import json
from pathlib import Path

from .curriculum import build_lock, load_recipe, run_curriculum
from .models import digest, now
from .quality import atomic_json


def migrate_deepening(source,recipe_path,output):
    source,output=Path(source).resolve(),Path(output).resolve()
    if source==output or source in output.parents or output in source.parents:
        raise ValueError('Migration needs separate sibling build directories')
    if output.exists() and any(output.iterdir()): raise ValueError('Use an empty migration output')
    read=lambda p:json.loads(p.read_text())
    with build_lock(source):
        manifest=read(source/'manifest.json')
        old=read(source/'state.json')
        previous=read(source/'recipe.json')
        plan=read(source/'plan.json')
        inputs=read(source/'input_snapshot.json')
        if old.get('migration') or previous['generation'].get('allow_same_experience_deepening',False):
            raise ValueError('This policy transition can only be applied once')
        for name,expected in manifest['files'].items():
            if digest((source/name).read_bytes())!=expected:
                raise ValueError('Old build is not a clean, unchanged snapshot: '+name)
        if old['build_hash']!=digest([old['builder_sha256'],previous,inputs['input_hashes'],plan]):
            raise ValueError('Old build identity no longer binds its inputs')
        if any(a['status']=='running' for attempts in old['attempts'].values() for a in attempts):
            raise ValueError('Export an interrupted build with its original builder first')
        recipe=load_recipe(recipe_path)
        if recipe['generation'].get('allow_same_experience_deepening') is not True:
            raise ValueError('Explicitly opt into same-experience deepening')
        expected=deepcopy(previous)
        expected['generation']['allow_same_experience_deepening']=True
        if recipe!=expected:
            raise ValueError('Only same-experience deepening may change; evidence, quotas and thresholds stay fixed')
        run_curriculum(recipe_path,output,plan_only=True)
        fresh=read(output/'state.json')
        if read(output/'plan.json')!=plan or read(output/'input_snapshot.json')!=inputs:
            raise ValueError('Policy migration changed scenes or evidence')
        fresh['accepted']=deepcopy(old['accepted'])
        fresh['attempts']={sid:[dict(a,inherited_from_build=old['build_hash']) for a in attempts]
                           for sid,attempts in old['attempts'].items()}
        fresh['migration']={'kind':'same-event-deepening-v1','at':now(),
            'source_build_hash':old['build_hash'],'source_builder_sha256':old['builder_sha256'],
            'source_state_sha256':digest((source/'state.json').read_bytes()),
            'source_manifest_sha256':digest((source/'manifest.json').read_bytes()),
            'inherited_samples':{sid:digest(row) for sid,row in old['accepted'].items()},
            'policy_delta':{'allow_same_experience_deepening':[False,True]},
            'quality_thresholds_unchanged':True,'old_rejections_not_relabelled':True,
            'inherited_reviews_use_original_policy':True,
            'remaining_slots_get_finite_new_policy_attempts':True}
        atomic_json(output/'state.json',fresh)
        result=run_curriculum(recipe_path,output,plan_only=True)
        return {'accepted_preserved':len(old['accepted']),'remaining':len(result['gaps']),
                'output':str(output),'training_ready':False}


def migrate_repair_context(source,recipe_path,output):
    """Re-review remaining slots after fixing frozen-history duplicate handling."""
    source,output=Path(source).resolve(),Path(output).resolve()
    if source==output or source in output.parents or output in source.parents:
        raise ValueError('Migration needs separate sibling build directories')
    if output.exists() and any(output.iterdir()): raise ValueError('Use an empty migration output')
    read=lambda p:json.loads(p.read_text())
    with build_lock(source):
        manifest,old=read(source/'manifest.json'),read(source/'state.json')
        previous,plan,inputs=read(source/'recipe.json'),read(source/'plan.json'),read(source/'input_snapshot.json')
        ancestry=old.get('migration')
        while ancestry:
            if ancestry.get('kind')=='frozen-failure-context-v1':
                raise ValueError('Repair-context migration can only be applied once')
            ancestry=ancestry.get('previous_migration')
        if not any(s.get('frozen_case') for s in plan['slots']):
            raise ValueError('This migration requires frozen failure cases')
        if not manifest['gaps']: raise ValueError('Nothing to migrate')
        for name,expected in manifest['files'].items():
            if digest((source/name).read_bytes())!=expected:
                raise ValueError('Old build is not a clean, unchanged snapshot: '+name)
        if old['build_hash']!=digest([old['builder_sha256'],previous,inputs['input_hashes'],plan]):
            raise ValueError('Old build identity no longer binds its inputs')
        if any(a['status']=='running' for attempts in old['attempts'].values() for a in attempts):
            raise ValueError('Export an interrupted build with its original builder first')
        if load_recipe(recipe_path)!=previous:
            raise ValueError('Repair-context migration cannot change recipe, evidence, quotas or thresholds')
        run_curriculum(recipe_path,output,plan_only=True)
        fresh=read(output/'state.json')
        if read(output/'plan.json')!=plan or read(output/'input_snapshot.json')!=inputs:
            raise ValueError('Repair-context migration changed scenes or evidence')
        fresh['accepted']=deepcopy(old['accepted'])
        fresh['attempts']={sid:[dict(a,inherited_from_build=old['build_hash']) for a in attempts]
                           for sid,attempts in old['attempts'].items()}
        fresh['migration']={'kind':'frozen-failure-context-v1','at':now(),
            'source_build_hash':old['build_hash'],'source_builder_sha256':old['builder_sha256'],
            'source_state_sha256':digest((source/'state.json').read_bytes()),
            'source_manifest_sha256':digest((source/'manifest.json').read_bytes()),
            'inherited_samples':{sid:digest(row) for sid,row in old['accepted'].items()},
            'previous_migration':deepcopy(old.get('migration')),
            'policy_delta':'Frozen failures use their complete actual history for duplicate checks; same-scene train variants with different histories are allowed.',
            'quality_thresholds_unchanged':True,'old_rejections_not_relabelled':True,
            'inherited_reviews_use_original_policy':True,
            'remaining_slots_get_finite_new_policy_attempts':True}
        atomic_json(output/'state.json',fresh)
        result=run_curriculum(recipe_path,output,plan_only=True)
        return {'accepted_preserved':len(old['accepted']),'remaining':len(result['gaps']),
                'output':str(output),'training_ready':False}
