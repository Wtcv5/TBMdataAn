"""Small algebraic checks before interpreting research training outcomes."""
import unittest
import torch
from twin56_experiment import Predictor,intervention,core_hash


class MechanismChecks(unittest.TestCase):
    def test_parameter_counts(self):
        for kind,n in dict(base=3065,regime=3165,bias=3069,uniform=3165,random=3165,lstm=3089).items():
            self.assertEqual(sum(p.numel() for p in Predictor(kind).parameters()),n)

    def test_shared_initial_core_and_exact_zero_correction(self):
        x=torch.randn(12,4,5);r=torch.arange(12)%4;states=[]
        for kind in ['base','regime','bias','uniform','random']:
            torch.manual_seed(42);model=Predictor(kind);states.append(core_hash(model.state_dict()))
            with torch.no_grad():
                h=model.encoder(x)[1][-1]
                self.assertTrue(torch.equal(model(x,r),model.head(h).squeeze(-1)))
        self.assertEqual(len(set(states)),1)

    def test_group_routing_and_gradient_isolation(self):
        model=Predictor('regime');x=torch.randn(4,4,5);r=torch.arange(4)
        with torch.no_grad():model.correction.bias.copy_(torch.arange(1,5,dtype=torch.float32))
        h=model.encoder(x)[1][-1]
        self.assertTrue(torch.allclose(model(x,r)-model.head(h).squeeze(-1),torch.arange(1,5,dtype=torch.float32),atol=1e-6))
        model.zero_grad();model(x[:1],r[:1]).sum().backward()
        self.assertEqual(float(model.correction.bias.grad[0]),1.)
        self.assertTrue((model.correction.bias.grad[1:]==0).all())
        self.assertTrue((model.correction.weight.grad[1:]==0).all())

    def test_interventions_change_only_source_correction(self):
        model=Predictor('regime')
        with torch.no_grad():model.correction.weight.normal_();model.correction.bias.normal_()
        source=model.state_dict()
        for mode in ['R1','R_reset','R_perm']:
            state=intervention(source,mode);self.assertEqual(core_hash(source),core_hash(state))
            for key in source:
                if not key.startswith('correction.'):self.assertTrue(torch.equal(source[key],state[key]))
        reset=intervention(source,'R_reset')
        self.assertTrue((reset['correction.weight']==0).all())
        permuted=intervention(source,'R_perm')
        self.assertTrue(torch.equal(permuted['correction.weight'],source['correction.weight'][[1,2,3,0]]))

    def test_permutation_has_declared_semantic_effect(self):
        source=Predictor('regime')
        with torch.no_grad():source.correction.weight.normal_();source.correction.bias.normal_()
        altered=Predictor('regime');altered.load_state_dict(intervention(source.state_dict(),'R_perm'))
        x=torch.randn(8,4,5);r=torch.arange(8)%4;permutation=torch.tensor([1,2,3,0])
        with torch.no_grad():self.assertTrue(torch.equal(altered(x,r),source(x,permutation[r])))


if __name__=='__main__':torch.set_num_threads(1);unittest.main(verbosity=2)
