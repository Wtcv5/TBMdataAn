"""Untrained prototype: mature response contexts condition a continuous-time observer.

This is a predictive latent flow, not a certified TBM physical model or simulator.
Current/past observed features condition forecasting; no future command is accepted.
The caller supplies a NOMINAL forecast horizon, never the realized label delay.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def summary(x):
    span=x[:,-1,6]-x[:,0,6]
    return torch.cat([x[:,-1,:6],x[:,:,:6].mean(1),x[:,:,:6].std(1,unbiased=False),
                      (x[:,-1,:6]-x[:,0,:6])/span.clamp_min(1e-6)[:,None],span[:,None]],dim=-1)


class ResponseContextFlow(nn.Module):
    def __init__(self,state_dim=12,context_dim=16,rank=3,max_step_minutes=.05):
        super().__init__()
        if min(state_dim,context_dim,rank)<=0 or max_step_minutes<=0:raise ValueError('Positive dimensions and numerical step required')
        self.state_dim=state_dim;self.context_dim=context_dim;self.rank=rank;self.max_step_minutes=max_step_minutes
        self.context_encoder=nn.Sequential(nn.Linear(27,32),nn.GELU(),nn.Linear(32,context_dim))
        self.context_query=nn.Linear(25,context_dim)
        self.null_context=nn.Parameter(torch.zeros(1,1,context_dim))
        self.operator=nn.Linear(context_dim,state_dim+2*state_dim*rank)
        self.drive=nn.Linear(6,state_dim)
        self.nonlinearity=nn.Linear(state_dim,state_dim)
        self.observer=nn.GRUCell(6,state_dim)
        self.readout=nn.Sequential(nn.Linear(state_dim,16),nn.GELU(),nn.Linear(16,1))

    def infer_context(self,history,support_history,support_response,support_horizon_minutes,valid,maturity_seconds,history_start_seconds):
        b,k=support_response.shape
        if valid.dtype!=torch.bool or valid.shape!=(b,k):raise ValueError('Boolean support mask required')
        if not torch.isfinite(maturity_seconds[valid]).all() or not torch.isfinite(history_start_seconds).all():raise ValueError('Finite maturity and query timestamps required')
        if torch.any(valid & (maturity_seconds>=history_start_seconds[:,None])):
            raise ValueError('Every used response must mature strictly before query history starts')
        if not torch.isfinite(support_history).all() or not torch.isfinite(support_response).all():raise ValueError('Finite supports required')
        if not torch.isfinite(support_horizon_minutes).all() or torch.any(valid & (support_horizon_minutes<=0)):raise ValueError('Support response horizons must be finite and positive')
        sx=summary(support_history.reshape(b*k,*support_history.shape[2:])).reshape(b,k,25)
        token=self.context_encoder(torch.cat([sx,support_response[:,:,None],support_horizon_minutes[:,:,None]],dim=-1))
        token=torch.cat([token,self.null_context.expand(b,-1,-1)],dim=1)
        mask=torch.cat([valid,torch.ones(b,1,dtype=torch.bool,device=valid.device)],dim=1)
        q=self.context_query(summary(history));score=(token*q[:,None]).sum(-1)/math.sqrt(self.context_dim)
        score=score.masked_fill(~mask,float('-inf'));return (score.softmax(1)[:,:,None]*token).sum(1)

    def dynamics(self,z,context,observed):
        """A(context) has negative symmetric part; bounded drive is nonlinear.

        This bounds the ideal fixed-context latent ODE for finite parameters. It
        neither proves stability of the full observer nor of a physical TBM.
        """
        raw=self.operator(context);d=self.state_dim;r=self.rank
        damping=F.softplus(raw[:,:d]);u=raw[:,d:d+d*r].reshape(-1,d,r);v=raw[:,d+d*r:].reshape(-1,d,r)
        skew=(u@((v.transpose(1,2)@z[:,:,None]))-v@((u.transpose(1,2)@z[:,:,None]))).squeeze(-1)
        return -damping*z+skew+torch.tanh(self.nonlinearity(z)+self.drive(observed))

    def evolve(self,z,minutes,context,observed):
        if not torch.isfinite(minutes).all() or torch.any(minutes<0):raise ValueError('Finite nonnegative duration required')
        steps=max(1,math.ceil(float(minutes.detach().max())/self.max_step_minutes));dt=minutes[:,None]/steps
        for _ in range(steps):
            k1=self.dynamics(z,context,observed)
            k2=self.dynamics(z+dt*k1/2,context,observed)
            k3=self.dynamics(z+dt*k2/2,context,observed)
            k4=self.dynamics(z+dt*k3,context,observed)
            z=z+dt*(k1+2*k2+2*k3+k4)/6
        return z

    def forward(self,history,support_history,support_response,support_horizon_minutes,valid,maturity_seconds,history_start_seconds,nominal_horizon_seconds):
        if history.ndim!=3 or history.shape[-1]!=7 or history.shape[1]<2:raise ValueError('At least2 chronological observations with7features required')
        if not torch.isfinite(history).all() or torch.any(torch.diff(history[:,:,6],dim=1)<=0):raise ValueError('Finite chronological history required')
        context=self.infer_context(history,support_history,support_response,support_horizon_minutes,valid,maturity_seconds,history_start_seconds)
        state=history.new_zeros(len(history),self.state_dim)
        state=self.observer(history[:,0,:6],state)
        for i in range(1,history.shape[1]):
            state=self.evolve(state,history[:,i,6]-history[:,i-1,6],context,history[:,i-1,:6])
            state=self.observer(history[:,i,:6],state)
        future=self.evolve(state,nominal_horizon_seconds/60,context,history[:,-1,:6])
        # Raw log torque increment. Zero horizon is exactly zero; training must
        # convert this to the common standardized label convention explicitly.
        return (self.readout(future)-self.readout(state)).squeeze(-1)
