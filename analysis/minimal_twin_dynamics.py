"""Small neural source predictor plus two fitted dynamic coefficients.

The latent continuous-time evolution is linear between observations; shared
nonlinear observation updates and readout make the overall predictor nonlinear.
No free correction bases, target encoder, attention, or neural ODE solver.
"""
import torch
from torch import nn
from torch.nn import functional as F


def archive_features(history,response_raw,horizon,valid):
    """Six observed operating means, response-rate mean/std, horizon, availability."""
    w=valid.to(history.dtype);count=w.sum(1).clamp_min(1)
    mean=(history[:,:,-1,:6]*w[:,:,None]).sum(1)/count[:,None]
    rate=response_raw/horizon.clamp_min(1e-6)
    rate_mean=(rate*w).sum(1)/count
    rate_std=(((rate-rate_mean[:,None]).square()*w).sum(1)/count).sqrt()
    hm=(horizon*w).sum(1)/count
    return torch.cat([mean,rate_mean[:,None],rate_std[:,None],hm[:,None],valid.any(1).to(history.dtype)[:,None]],1)


class MinimalTwinDynamics(nn.Module):
    def __init__(self,state_dim=8):
        super().__init__();self.state_dim=state_dim
        self.source_operator=nn.Linear(10,3*state_dim)
        self.observation=nn.Linear(6+state_dim,state_dim)
        self.drive=nn.Linear(6,state_dim)
        self.readout=nn.Sequential(nn.Linear(state_dim,state_dim),nn.Tanh(),nn.Linear(state_dim,1))

    def matrix(self,features,alpha,constrained=True):
        d=self.state_dim;raw=self.source_operator(features);a,u,v=raw.split(d,dim=-1)
        skew=u[:,:,None]*v[:,None,:]-v[:,:,None]*u[:,None,:]
        damping=F.softplus(a+alpha[1]) if constrained else F.softplus(a)+alpha[1]
        return (1+alpha[0])*skew-torch.diag_embed(damping)

    def forward(self,history,features,alpha=None,constrained=True,horizon_seconds=20.):
        if alpha is None:alpha=history.new_zeros(2)
        if not torch.isfinite(history).all() or torch.any(torch.diff(history[:,:,6],dim=1)<=0):raise ValueError('Chronological finite observations required')
        if horizon_seconds<0:raise ValueError('Nonnegative nominal horizon required')
        b,n,_=history.shape;d=self.state_dim;op=self.matrix(features,alpha,constrained)
        # Homogeneous-coordinate matrix exponential integrates affine latent
        # dynamics exactly under the fixed observed conditioning of each interval.
        dt=torch.cat([torch.diff(history[:,:,6],dim=1),history.new_full((b,1),horizon_seconds/60)],1)
        forcing=torch.tanh(self.drive(history[:,:,:6]))
        augmented=history.new_zeros(b,n,d+1,d+1)
        augmented[:,:,:d,:d]=op[:,None]
        augmented[:,:,:d,d]=forcing
        transition=torch.matrix_exp(augmented*dt[:,:,None,None])
        state=history.new_zeros(b,d)
        state=torch.tanh(self.observation(torch.cat([history[:,0,:6],state],1)))
        for i in range(n-1):
            state=(transition[:,i,:d,:d]@state[:,:,None]).squeeze(-1)+transition[:,i,:d,d]
            state=torch.tanh(self.observation(torch.cat([history[:,i+1,:6],state],1)))
        future=(transition[:,-1,:d,:d]@state[:,:,None]).squeeze(-1)+transition[:,-1,:d,d]
        return (self.readout(future)-self.readout(state)).squeeze(-1)
