"""Synthetic checks for scientific-protocol guardrails; no research fitting."""
import copy
import json
import unittest
from datetime import datetime, timedelta

from validate_regime_evidence_spec import (FOLDER, REQUIRED_MODELS, digest,
    validate_spec, validate_registry)


class EvidenceSpecChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path=FOLDER/'protocol.json'
        cls.spec=json.loads(cls.path.read_text(encoding='utf-8'))

    def test_specification_complete(self):
        self.assertEqual(validate_spec(self.spec),[])

    def test_cannot_switch_to_reverse_winner(self):
        s=copy.deepcopy(self.spec);s['primary_direction']='TBM9_to_TBM10'
        self.assertTrue(validate_spec(s))

    def test_factorial_target_regime_is_required(self):
        s=copy.deepcopy(self.spec);s['models']=[m for m in s['models'] if m['id']!='R0']
        self.assertTrue(validate_spec(s))

    def test_head_ablation_requires_same_source(self):
        s=copy.deepcopy(self.spec)
        next(m for m in s['models'] if m['id']=='R_reset')['shared_source_group']='different_source'
        self.assertTrue(validate_spec(s))

    def test_future_information_and_zero_filtering_rejected(self):
        s=copy.deepcopy(self.spec);s['task']['future_features_allowed']=True;s['task']['retain_future_zero_labels']=False
        self.assertTrue(validate_spec(s))

    def test_cannot_retune_target_thresholds(self):
        s=copy.deepcopy(self.spec);s['regimes']['thresholds_reestimated_on_target']=True
        self.assertTrue(validate_spec(s))

    def test_cannot_count_specs_as_training(self):
        s=copy.deepcopy(self.spec);s['new_neural_fits']=10
        self.assertTrue(validate_spec(s))

    def test_field_order_cannot_change(self):
        s=copy.deepcopy(self.spec);s['task']['features'][0:2]=['T','F']
        self.assertTrue(validate_spec(s))

    def test_reference_model_set_cannot_disappear(self):
        s=copy.deepcopy(self.spec);del s['additional_baseline_ids']
        self.assertTrue(validate_spec(s))

    def test_independent_minimum_cannot_be_relaxed_after_outcomes(self):
        s=copy.deepcopy(self.spec);s['independence']['minimum_running_days']=1
        self.assertTrue(validate_spec(s))

    def test_template_is_not_execution_evidence(self):
        r=json.loads((FOLDER/'execution_registry.template.json').read_text())
        self.assertTrue(validate_registry(self.spec,r,digest(self.path)))

    def complete_synthetic_metadata(self):
        # A real small file serves as every synthetic artifact reference. These
        # are deliberately NOT scientific models/data: the checker promises
        # only file/declaration integrity and further checks remain mandatory.
        ref={'path':str(self.path),'sha256':digest(self.path)}
        r=json.loads((FOLDER/'execution_registry.template.json').read_text())
        r.update(protocol_sha256=digest(self.path),batch_id='SYNTHETIC_ONLY',
            new_batch_first_record='2024-10-30 00:00:00',independent_period_start='2024-10-30 00:00:00',
            independent_period_end_exclusive='2024-11-29 00:00:00',
            final_models_frozen_at_utc='2026-11-02T00:00:00Z',new_label_values_first_accessed_at_utc=None)
        r['certifications']={k:{'status':'verified','evidence':dict(ref)} for k in self.spec['independence']['required_certifications']}
        r['data_files']=[dict(role=role,artifact=dict(ref),windows=n,running_days=12) for role,n in [('source_train',5000),('source_validation',800),('target_train',1000),('target_validation',1000),('independent_evaluation',1000)]]
        r['data_files'][-1].update(first_history_time='2024-10-30 01:00:00',last_label_time='2024-11-28 23:00:00')
        r['target_budget_manifests']={str(n):dict(ref) for n in [100,500,1000]}
        r['normalization_file']=dict(ref);r['regime_config_file']=dict(ref)
        statistical=set(self.spec['additional_baseline_ids'])-{'L0','L1','LS'}
        for budget in self.spec['target_budgets']:
            for key in list(REQUIRED_MODELS)+self.spec['additional_baseline_ids']:
                for seed in [None] if key=='P' or key in statistical else self.spec['seeds']:
                    binding=dict(model_id=key,budget=budget,seed=seed,checkpoint=dict(ref))
                    if key in ['R1','R_reset','R_perm']:
                        binding.update(source_checkpoint=dict(ref),pre_adaptation_checkpoint=dict(ref),
                            pre_adaptation_core_and_original_head_sha256=ref['sha256'],intervention_verification_file=dict(ref))
                    r['model_bindings'].append(binding)
        return r

    def test_complete_synthetic_metadata_only_passes_binding_check(self):
        self.assertEqual(validate_registry(self.spec,self.complete_synthetic_metadata(),digest(self.path)),[])

    def test_changed_model_hash_rejected(self):
        r=self.complete_synthetic_metadata();r['model_bindings'][1]['checkpoint']['sha256']='0'*64
        self.assertTrue(validate_registry(self.spec,r,digest(self.path)))

    def test_exposed_period_rejected(self):
        r=self.complete_synthetic_metadata();r['independent_period_start']='2024-10-28 00:00:00'
        self.assertTrue(validate_registry(self.spec,r,digest(self.path)))

    def test_label_access_before_model_freeze_rejected(self):
        r=self.complete_synthetic_metadata();r['new_label_values_first_accessed_at_utc']='2026-11-01T00:00:00Z'
        self.assertTrue(validate_registry(self.spec,r,digest(self.path)))

    def test_incomplete_budget_and_reset_binding_rejected(self):
        r=self.complete_synthetic_metadata();del r['target_budget_manifests']['500']
        r['model_bindings']=[b for b in r['model_bindings'] if b['model_id']!='R_reset']
        self.assertTrue(validate_registry(self.spec,r,digest(self.path)))

    def test_independent_coverage_shortage_rejected(self):
        r=self.complete_synthetic_metadata();r['data_files'][-1]['running_days']=3
        self.assertTrue(validate_registry(self.spec,r,digest(self.path)))

    def test_shared_core_hash_mismatch_rejected(self):
        r=self.complete_synthetic_metadata()
        next(b for b in r['model_bindings'] if b['model_id']=='R_perm')['pre_adaptation_core_and_original_head_sha256']='0'*64
        self.assertTrue(validate_registry(self.spec,r,digest(self.path)))


if __name__=='__main__':unittest.main(verbosity=2)
