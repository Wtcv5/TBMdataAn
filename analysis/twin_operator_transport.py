"""Prototype of paired-section conditioned transport of a predictive latent flow.

Source-section responses and mature target/source calibration pairs have distinct
roles. This is NOT a physical torque law, a proved coordinate identification, or
an accuracy claim. Orthogonal transport and positive damping are known ideas.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from response_context_flow import ResponseContextFlow, summary


class TwinOperatorTransport(ResponseContextFlow):
    def __init__(self,state_dim=12,context_dim=16,rank=3,max_step_minutes=.05):
        super().__init__(state_dim,context_dim,rank,max_step_minutes)
        self.paired_encoder=nn.Sequential(nn.Linear(27+context_dim,32),nn.GELU(),nn.Linear(32,context_dim))
        self.paired_query=nn.Linear(25+context_dim,context_dim)
        self.rotation_head=nn.Linear(context_dim,state_dim*(state_dim-1)//2,bias=False)
        self.rate_head=nn.Linear(context_dim,state_dim,bias=False)
        nn.init.zeros_(self.rotation_head.weight);nn.init.zeros_(self.rate_head.weight)
        self.register_buffer('upper_indices',torch.triu_indices(state_dim,state_dim,1),persistent=False)

    def source_context(self,history,bank,start,query_bin,target_machine):
        if bank['role']!='source' or bank['machine']==target_machine:
            raise ValueError('A distinct source-machine response archive is required')
        valid=bank['valid']
        if torch.any(valid & bank['bin'].ne(query_bin[:,None])):
            raise ValueError('Source response is outside its declared corresponding candidate section')
        if torch.any(~valid.any(1)):
            raise ValueError('No qualified source archive for a query; do not silently substitute self context')
        return self.infer_context(history,bank['history'],bank['response'],bank['horizon_minutes'],valid,bank['maturity'],start)

    def calibration_context(self,history,source_context,pairs,start,target_machine):
        if pairs['machine']!=target_machine:raise ValueError('Calibration responses must belong to target machine')
        b,j=pairs['response'].shape;valid=pairs['valid']
        if valid.dtype!=torch.bool:raise ValueError('Boolean calibration mask required')
        if not torch.isfinite(pairs['response']).all() or not torch.isfinite(pairs['history']).all():raise ValueError('Finite calibration observations required')
        if not torch.isfinite(pairs['maturity'][valid]).all() or torch.any(valid & (pairs['maturity']>=start[:,None])):
            raise ValueError('Calibration target responses must mature before current query history')
        if torch.any(valid & (pairs['maturity']<=pairs['start'])):raise ValueError('Calibration response must occur after its historical input')
        if not torch.isfinite(pairs['horizon_minutes']).all() or torch.any(valid & (pairs['horizon_minutes']<=0)):
            raise ValueError('Finite positive mature response horizons required')
        # All records supplied here are earlier target queries. Source archives
        # must already have been available at those queries, not just now.
        bank=pairs['source'];source_valid=bank['valid']
        if bank['role']!='source' or bank['machine']==target_machine:raise ValueError('Invalid paired source identity')
        if torch.any(valid & ~source_valid.any(-1)):raise ValueError('A valid calibration response has no paired source archive')
        active=source_valid & valid[:,:,None]
        if torch.any(active & bank['bin'].ne(pairs['bin'][:,:,None])):raise ValueError('Calibration source and target sections differ')
        if not torch.isfinite(bank['maturity'][active]).all() or torch.any(active & (bank['maturity']>=pairs['start'][:,:,None])):
            raise ValueError('Calibration source archive was not mature at the historical target query')
        # Pad masked calibration records with a finite source record solely for
        # encoding. The resulting token is removed by the calibration mask.
        k=source_valid.shape[-1]
        flat={name:(value.reshape(b*j,*value.shape[2:]) if isinstance(value,torch.Tensor) else value) for name,value in bank.items()}
        flat_valid=active.reshape(b*j,k)
        flat['valid']=flat_valid
        h=pairs['history'].reshape(b*j,*pairs['history'].shape[2:])
        sc=self.infer_context(h,flat['history'],flat['response'],flat['horizon_minutes'],flat_valid,
                              flat['maturity'],pairs['start'].reshape(-1)).reshape(b,j,self.context_dim)
        features=torch.cat([summary(h).reshape(b,j,25),sc,pairs['response'][:,:,None],pairs['horizon_minutes'][:,:,None]],-1)
        token=self.paired_encoder(features)
        # A zero null token guarantees exactly zero calibration with no pairs.
        token=torch.cat([token,token.new_zeros(b,1,self.context_dim)],1)
        mask=torch.cat([valid,torch.ones(b,1,dtype=torch.bool,device=valid.device)],1)
        q=self.paired_query(torch.cat([summary(history),source_context],-1))
        scores=(token*q[:,None]).sum(-1)/math.sqrt(self.context_dim)
        return (scores.masked_fill(~mask,float('-inf')).softmax(1)[:,:,None]*token).sum(1)

    def reconstruct_operator(self,source_context,calibration_context):
        d=self.state_dim;r=self.rank;raw=self.operator(source_context)
        damping=raw[:,:d];u=raw[:,d:d+d*r].reshape(-1,d,r);v=raw[:,d+d*r:].reshape(-1,d,r)
        skew_source=u@v.transpose(1,2)-v@u.transpose(1,2)
        values=self.rotation_head(calibration_context)
        generator=values.new_zeros(len(values),d,d)
        generator[:,self.upper_indices[0],self.upper_indices[1]]=values
        generator=generator-generator.transpose(1,2)
        rotation=torch.matrix_exp(generator)
        target_damping=F.softplus(damping+self.rate_head(calibration_context))
        inner=skew_source-torch.diag_embed(target_damping)
        target=rotation@inner@rotation.transpose(1,2)
        source=skew_source-torch.diag_embed(F.softplus(damping))
        return target,source,rotation,target_damping

    def evolve_operator(self,z,minutes,operator,observed):
        if not torch.isfinite(minutes).all() or torch.any(minutes<0):raise ValueError('Finite nonnegative duration required')
        steps=max(1,math.ceil(float(minutes.detach().max())/self.max_step_minutes));dt=minutes[:,None]/steps
        def f(state):return (operator@state[:,:,None]).squeeze(-1)+torch.tanh(self.nonlinearity(state)+self.drive(observed))
        for _ in range(steps):
            a=f(z);b=f(z+dt*a/2);c=f(z+dt*b/2);e=f(z+dt*c)
            z=z+dt*(a+2*b+2*c+e)/6
        return z

    def freeze_source_for_target_identification(self):
        for p in self.parameters():p.requires_grad_(False)
        for layer in [self.paired_encoder,self.paired_query,self.rotation_head,self.rate_head]:
            for p in layer.parameters():p.requires_grad_(True)

    def forward(self,history,source_bank,calibration_pairs,history_start,query_bin,nominal_horizon_seconds,target_machine='TBM9',return_details=False):
        if not torch.isfinite(history).all() or torch.any(torch.diff(history[:,:,6],dim=1)<=0):raise ValueError('Chronological finite target history required')
        source=self.source_context(history,source_bank,history_start,query_bin,target_machine)
        calibration=self.calibration_context(history,source,calibration_pairs,history_start,target_machine)
        op,prior,q,rates=self.reconstruct_operator(source,calibration)
        state=history.new_zeros(len(history),self.state_dim);state=self.observer(history[:,0,:6],state)
        for i in range(1,history.shape[1]):
            state=self.evolve_operator(state,history[:,i,6]-history[:,i-1,6],op,history[:,i-1,:6])
            state=self.observer(history[:,i,:6],state)
        future=self.evolve_operator(state,nominal_horizon_seconds/60,op,history[:,-1,:6])
        delta=(self.readout(future)-self.readout(state)).squeeze(-1)
        if return_details:return delta,dict(operator=op,source_operator=prior,rotation=q,damping=rates,source_context=source,calibration_context=calibration)
        return delta
