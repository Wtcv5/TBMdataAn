"""Read-only scientific protocol/binding checks. Never train or read label values.

Default: validate the specification and report the incomplete template separately.
--registry: validate an actual binding file; incomplete bindings exit with code2.
Only an explicitly requested --output writes a report. Artifact hashes and
declared metadata are checked; certification truth and tensor equality still
require the evidence replay described in the research protocol.
"""
import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'analysis/outputs/regime_evidence_spec_v1'
REQUIRED_MODELS={'P':0,'G0':3209,'G1':3209,'GS':3209,'R0':3309,'R1':3309,
                 'RS':3309,'R_reset':3309,'R_perm':3309,'B1':3213,'U1':3309,'N1':3309}
ROLES={'source_train','source_validation','target_train','target_validation','independent_evaluation'}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def validate_spec(s):
    errors=[]
    def require(ok,msg):
        if not ok:errors.append(msg)
    require(s.get('protocol_id')=='regime_evidence_spec_v1','protocol_id differs from v1')
    require(s.get('state')=='specified_not_executed','Specification must not assert executed evidence')
    require(s.get('new_neural_fits')==0 and s.get('new_acceptance_scores')==0,'Writing specifications is not training/scoring')
    require(s.get('historical_neural_fits')==651,'Historical count must remain651')
    require(s.get('old_branch_status')=='closed_no_consistent_independent_prediction_gain','Old branch closure must remain')
    require(s.get('primary_direction')=='TBM10_to_TBM9','Do not switch the primary to the observed reverse winner')
    require(s.get('seeds')==[42,43,44,45,46],'Seeds must remain42..46')
    require(s.get('target_budgets')==[100,500,1000] and s.get('nested_budgets') is True,'Missing nested100/500/1000budget design')
    b=s.get('budgets',{})
    require(b==dict(source_train=5000,source_validation=800,target_validation=1000,independent_evaluation_max=3000),'Data budgets changed')
    t=s.get('task',{})
    require(t.get('history_steps')==4 and t.get('features')==['F','T','n','v','n_set','v_set','relative_time_minutes'],'Expected fixed4x7actual history and field order')
    require(t.get('horizon_seconds')==[20,25] and t.get('maximum_gap_seconds')==60,'Prediction task changed')
    require(t.get('retain_future_zero_labels') is True and t.get('future_features_allowed') is False,'Future zeros/leakage policy invalid')
    r=s.get('regimes',{})
    require(r.get('scale_source')=='source_train_inputs_only' and r.get('threshold_quantile')==.75,'Regime scales/thresholds must use source training only')
    require(r.get('thresholds_reestimated_on_target') is False and r.get('merge_sparse_groups') is False,'Do not retune thresholds/merge sparse groups')
    require(r.get('encoding')=={'0':'R1','1':'R3','2':'R2','3':'R4'},'Regime numeric encoding differs from frozen implementation')
    rows=s.get('models',[]);models={m.get('id'):m for m in rows}
    require(len(models)==len(rows),'Duplicate model IDs')
    require(set(models)==set(REQUIRED_MODELS),'Candidate/control matrix changed')
    for key,n in REQUIRED_MODELS.items():require(key in models and models[key].get('parameters')==n,f'Missing/wrong model {key}')
    for key in ['G0','R0']:require(models.get(key,{}).get('training')=='target_only',f'{key}must be target-only for factorial')
    for key in ['G1','R1','R_reset','R_perm']:require(models.get(key,{}).get('training')=='source_then_target',f'{key}must use source then target')
    joint=[models.get(k,{}) for k in ['R1','R_reset','R_perm']]
    require(all(m.get('shared_source_group')=='joint_regime_source' for m in joint),'Head interventions must share source core/checkpoint')
    require([m.get('head_intervention') for m in joint]==['retain','zero_only_correction','permute_only_correction'],'Missing retained/reset/permuted head controls')
    require(models.get('R_perm',{}).get('head_permutation')==[1,2,3,0],'Head permutation must be fixed before outcomes')
    require(s.get('additional_baseline_ids')==['L0','L1','LS','Ridge_target','Ridge_source','Ridge_pool','HistGB_target','HistGB_source','HistGB_pool'],'Fixed mainstream reference set missing/changed')
    f=s.get('factorial',{})
    require([f.get(k) for k in ['plain_target','plain_transfer','regime_target','regime_transfer']]==['G0','G1','R0','R1'],'Incomplete2x2matrix')
    opt=s.get('neural_optimization',{})
    require(opt.get('target',{}).get('epoch_zero_eligible') is True and opt.get('paired_batch_order') is True,'Epoch0/paired optimization missing')
    require(opt.get('outcome_driven_restarts_allowed') is False,'Outcome-driven restarts prohibited')
    ind=s.get('independence',{})
    require(ind.get('earliest_history_start')=={'TBM9':'2024-10-30 00:00:00','TBM10':'2024-11-24 00:00:00'},'Independent date gates changed')
    require(ind.get('period_calendar_days')==30 and ind.get('half_period_calendar_days')==15,'Lock30day period and15day halves')
    require(ind.get('minimum_windows')==1000 and ind.get('minimum_running_days')==10,'Independent coverage floor changed')
    require(ind.get('required_certifications')==['device_and_tunnel_mapping','export_provenance','no_previous_label_exposure','field_units_and_semantics','sensor_time_alignment','measurement_compatibility'],'Qualification requirements missing/changed')
    require(ind.get('exposed_period_reuse_allowed') is False and ind.get('extend_after_outcomes_allowed') is False,'Exposed data reuse/period extension prohibited')
    ev=s.get('evaluation',{})
    require(ev.get('practical_gain_target_percent')==2.,'Prospective practical gain target must be explicit and fixed')
    require(ev.get('bootstrap_unit')=='query_day' and ev.get('bootstrap_samples')==1000,'Use paired day-block uncertainty')
    require(ev.get('all_seeds_win_required') is False and ev.get('pvalue_only_decision_allowed') is False,'Do not require all-seed wins or pvalue-only decisions')
    return errors


def validate_registry(s,registry,protocol_hash,root=ROOT):
    errors=[]
    def require(ok,msg):
        if not ok:errors.append(msg)
    def artifact(record,description):
        if not isinstance(record,dict) or not record.get('path') or not record.get('sha256'):
            errors.append(description+': missing path/sha256');return
        p=Path(record['path']);p=p if p.is_absolute() else root/p
        if not p.is_file():errors.append(description+': file missing');return
        require(digest(p)==record['sha256'],description+': SHA256 mismatch')
    def parse(value,description,utc=False):
        try:
            d=datetime.fromisoformat(value.replace('Z','+00:00'))
            if utc:
                if d.tzinfo is None or d.utcoffset()!=timedelta(0):raise ValueError('UTC offset required')
            elif d.tzinfo is not None:raise ValueError('Use local Asia/Shanghai naive sensor time')
            return d
        except (ValueError,TypeError,AttributeError):errors.append(description+': invalid/missing datetime');return None
    require(registry.get('protocol_id')==s['protocol_id'],'Registry protocol ID mismatch')
    require(registry.get('protocol_sha256')==protocol_hash,'Registry must bind exact protocol SHA256')
    direction=registry.get('direction');machine=registry.get('target_machine')
    require(direction in [s['primary_direction']]+s['secondary_directions'],'Unsupported direction')
    require((direction,machine) in [('TBM10_to_TBM9','TBM9'),('TBM9_to_TBM10','TBM10')],'Direction/target machine mismatch')
    require(bool(registry.get('batch_id')),'Missing certified new batch ID')
    ind=s['independence']
    first=parse(registry.get('new_batch_first_record'),'new batch first record')
    start=parse(registry.get('independent_period_start'),'period start')
    end=parse(registry.get('independent_period_end_exclusive'),'period end')
    if start and machine in ind['earliest_history_start']:
        require(start>=datetime.fromisoformat(ind['earliest_history_start'][machine]),'Period starts in exposed/embargo interval')
    if first and start:require(first==start,'Start must be first genuine new-batch record;no later chosen subperiod')
    if start and end:require(end-start==timedelta(days=ind['period_calendar_days']),'Locked period must be exactly30calendar days')
    frozen=parse(registry.get('final_models_frozen_at_utc'),'models frozen timestamp',True)
    accessed=registry.get('new_label_values_first_accessed_at_utc')
    if accessed is not None:
        accessed=parse(accessed,'first label access timestamp',True)
        if frozen and accessed:require(frozen<accessed,'Models must freeze before first new-label access')
    for key in ind['required_certifications']:
        cert=registry.get('certifications',{}).get(key,{})
        require(cert.get('status')=='verified',key+': certification not verified')
        artifact(cert.get('evidence'),key+' evidence')
    files=registry.get('data_files',[])
    roles=[r.get('role') for r in files]
    require(set(roles)==ROLES and len(roles)==len(ROLES),'Bind one immutable dataset/manifest for each of5data roles')
    for row in files:
        role=row.get('role');artifact(row.get('artifact'),str(role)+' dataset')
        n=row.get('windows',0);days=row.get('running_days',0)
        if role in ['source_train','source_validation','target_validation']:
            require(n==s['budgets'][role],str(role)+': window budget mismatch')
        if role=='target_train':require(isinstance(n,int) and n>=max(s['target_budgets']),'Training pool smaller than largest budget')
        if role=='independent_evaluation':
            require(isinstance(n,int) and ind['minimum_windows']<=n<=s['budgets']['independent_evaluation_max'],'Independent window count outside fixed limits')
            require(isinstance(days,int) and days>=ind['minimum_running_days'],'Insufficient independent running days')
            fs=parse(row.get('first_history_time'),'first independent history')
            le=parse(row.get('last_label_time'),'last independent label')
            if fs and le and start and end:require(start<=fs<=le<end,'History/label outside locked period')
    require(set(registry.get('target_budget_manifests',{}))=={'100','500','1000'},'Missing nested-budget manifests')
    for key,record in registry.get('target_budget_manifests',{}).items():artifact(record,'budget'+key+' manifest')
    artifact(registry.get('normalization_file'),'fixed100normalization')
    artifact(registry.get('regime_config_file'),'source-only regime configuration')
    bindings=registry.get('model_bindings',[]);index={}
    allowed_ids=set(REQUIRED_MODELS)|set(s['additional_baseline_ids'])
    statistical=set(s['additional_baseline_ids'])-{'L0','L1','LS'}
    for b in bindings:
        key=(b.get('model_id'),b.get('budget'),b.get('seed'))
        require(b.get('model_id') in allowed_ids,'Unregistered model ID '+str(b.get('model_id')))
        require(b.get('budget') in s['target_budgets'],'Unregistered target budget')
        expected_seeds=[None] if b.get('model_id')=='P' or b.get('model_id') in statistical else s['seeds']
        require(b.get('seed') in expected_seeds,'Unexpected seed for model '+str(b.get('model_id')))
        require(key not in index,'Duplicate model binding '+str(key));index[key]=b
        if b.get('model_id')!='P':artifact(b.get('checkpoint'),str(key)+' checkpoint')
    ids=list(REQUIRED_MODELS)+s['additional_baseline_ids']
    for budget in s['target_budgets']:
        for model_id in ids:
            seeds=[None] if model_id=='P' or model_id in statistical else s['seeds']
            for seed in seeds:require((model_id,budget,seed) in index,'Missing model binding '+str((model_id,budget,seed)))
        for seed in s['seeds']:
            trio=[index.get((key,budget,seed),{}) for key in ['R1','R_reset','R_perm']]
            source=[b.get('source_checkpoint',{}).get('sha256') for b in trio]
            core=[b.get('pre_adaptation_core_and_original_head_sha256') for b in trio]
            require(all(source) and len(set(source))==1,'Head interventions do not share bound source checkpoint')
            require(all(core) and len(set(core))==1,'Head interventions lack equal pre-adaptation core hashes')
            for b in trio:
                if b:
                    artifact(b.get('source_checkpoint'),'joint source checkpoint')
                    artifact(b.get('pre_adaptation_checkpoint'),'pre-adaptation checkpoint')
                    artifact(b.get('intervention_verification_file'),'intervention tensor verification')
    return errors


def main():
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path,default=FOLDER/'protocol.json')
    p.add_argument('--registry',type=Path);p.add_argument('--output',type=Path);args=p.parse_args()
    s=json.loads(args.protocol.read_text(encoding='utf-8'));spec_errors=validate_spec(s)
    registry_path=args.registry or FOLDER/'execution_registry.template.json'
    r=json.loads(registry_path.read_text(encoding='utf-8'))
    binding_errors=validate_registry(s,r,digest(args.protocol)) if not spec_errors else ['Specification invalid; registry not checked']
    result=dict(specification_status='passed' if not spec_errors else 'invalid',specification_errors=spec_errors,
        protocol_sha256=digest(args.protocol),registry=str(registry_path),
        execution_bindings_status='complete_for_further_execution_checks' if not binding_errors else 'incomplete',
        execution_binding_errors=binding_errors,scientific_effectiveness='not_assessed',
        qualification_limit='Checks file integrity and declared metadata only;does not certify provenance truth,nested windows or tensor equality without scientific evidence replay.',
        new_neural_fits=0,label_values_read=False,predictions_generated=0,acceptance_scores_generated=0)
    if args.output:args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='execution_binding_errors'},ensure_ascii=False,indent=2))
    print('Missing/invalid execution bindings:',len(binding_errors))
    if spec_errors:raise SystemExit(1)
    if args.registry and binding_errors:raise SystemExit(2)


if __name__=='__main__':main()
