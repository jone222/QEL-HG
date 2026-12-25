import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from qel_hg.config import QELConfig
from qel_hg.data import EntityData, BRANCHES
from qel_hg.model import QELHG, incidence_feedback
from qel_hg.retrieval import StrictRelationIndex
from qel_hg.metrics import expected_ranking, best_f1_threshold


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(11)
        self.facts=np.array([[0,0,0],[1,0,1],[1,1,0],[2,1,2],[2,2,1],[3,2,2]])
        self.sizes=[4,3,3]
        self.cfg=QELConfig(hidden_dim=16,projection_dim=8,interaction_rank=8,attention_heads=2,
             support_facts=4,retrieval_reservoir=6,slots_per_relation=2,relation_masking='strict_dm_ms',
             evidence_readout='post_feedback',dropout=0)
        features={};masks={};quality={};dims={}
        for (kind,branches),n in zip(BRANCHES.items(),self.sizes):
            features[kind]={b:torch.randn(n,5) for b in branches};masks[kind]=torch.ones(n,len(branches),dtype=torch.bool)
            quality[kind]=torch.zeros(n,1);dims['quality_'+kind]=1
            for b in branches:dims[kind+'_'+b]=5
        self.data=EntityData(features,masks,quality,dims);self.model=QELHG(dims,self.sizes,self.facts,self.cfg)

    def test_forward_backward_and_empty_evidence(self):
        q=torch.tensor([[0,0,0],[3,1,1]])
        r=torch.tensor([[0,1,2,3,4,5],[-1,-1,-1,-1,-1,-1]])
        out=self.model(q,r,self.model.encode(self.data),trace=True)
        self.assertEqual(tuple(out['logits'].shape),(2,))
        self.assertTrue(torch.isfinite(out['logits']).all())
        self.assertEqual(float(out['evidence_residual'][1].detach().abs().max()),0)
        out['logits'].sum().backward()
        for p in self.model.parameters():
            if p.grad is not None:self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(float(self.model.layers[1].stage1_query[0].weight.grad.abs().sum()),0)
        self.assertGreater(float(self.model.layers[1].stage2_query.weight.grad.abs().sum()),0)

    def test_native_strict_mask(self):
        with tempfile.TemporaryDirectory() as t:
            index=StrictRelationIndex(self.facts,self.sizes,11,Path(t));q=np.array([[1,0,0]])
            r=index.retrieve(q,6,1);f=self.facts[r[r>=0]]
            self.assertFalse(((f[:,:2]==q[0,:2]).all(-1)|(f[:,1:]==q[0,1:]).all(-1)).any());index.close()

    def test_candidate_independence_and_evidence_order(self):
        self.model.eval()
        q=torch.tensor([[3,0,2],[0,2,0]])
        r=torch.tensor([[0,1,2,3,-1,-1],[0,1,2,3,-1,-1]])
        with torch.inference_mode():
            e=self.model.encode(self.data)
            batch=self.model(q,r,e)['logits']
            single=torch.cat([self.model(q[i:i+1],r[i:i+1],e)['logits'] for i in range(2)])
            reordered=self.model(q,r[:,[3,1,0,2,4,5]],e)['logits']
        torch.testing.assert_close(batch,single,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(batch,reordered,atol=1e-6,rtol=1e-5)

    def test_feedback_has_gradient(self):
        a=torch.rand(1,2,2,3,requires_grad=True);ends=torch.tensor([[[0,1],[0,2],[1,2]]]);v=torch.ones(1,3,dtype=torch.bool)
        p,degree=incidence_feedback(a,ends,v,4);p.square().sum().backward()
        self.assertGreater(float(a.grad.abs().sum()),0);self.assertEqual(float(p[:,:,3].detach().abs().sum()),0)

    def test_metrics_ties_and_threshold(self):
        m=expected_ranking(np.zeros((2,30)),(1,2,3));self.assertAlmostEqual(m['Hit@1'],1/30)
        self.assertEqual(best_f1_threshold([0,1],[.2,.7]),.5)

if __name__=='__main__':unittest.main()
