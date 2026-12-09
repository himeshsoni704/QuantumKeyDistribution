"""Reduced measurement probability heads from the executed v3 CPU pilot.
Not a complete QKD or eavesdropping simulator. BKM07 assumes independent
binary SIFT comparison errors and an independent CTRL-X error probability.
E91 assumes a Werner state and independent outcome-insensitive arm losses.
"""
import torch

def prob(z,p,d=None):
    s=lambda a:torch.stack(a,-1); ex=lambda x:x.unsqueeze(-1)
    if p=='BB84':
        eta,bg,a,b=z.unbind(-1); sig=-torch.expm1(-ex(eta)*z.new_tensor([0,0,.1,.1,.5,.5])); gain=1-(1-ex(bg))*(1-sig); e=torch.where(z.new_tensor([0,1]*3).bool(),ex(b),ex(a)); err=sig*e+(1-sig)*ex(bg)*.5
        return s([1-gain,gain-err,err])
    if p=='BKM07':
        t,a,b,qx=z.unbind(-1); q=a+b-2*a*b; zero=torch.zeros_like(t)
        return torch.stack([s([1-t,t*(1-a)*(1-b),t*(1-a)*b,t*a*(1-b),t*a*b]),s([1-t,t*(1-q),t*q,zero,zero]),s([1-t,t*(1-qx),t*qx,zero,zero])],-2)
    v,a,b=z.unbind(-1); corr=-ex(v)*z.new_tensor([2**-.5,2**-.5,2**-.5,-2**-.5,1]); corr=corr if d is None else corr*(1-ex(d)*z.new_tensor([0,0,.15,.15,0])); both=a*b; sa=a*(1-b); sb=(1-a)*b; none=(1-a)*(1-b); e=lambda x:ex(x).expand_as(corr)
    return s([e(none),e(sa/2),e(sa/2),e(sb/2),e(sb/2),ex(both)*(1+corr)/4,ex(both)*(1-corr)/4,ex(both)*(1-corr)/4,ex(both)*(1+corr)/4])

def nll(c,q):return -(c*q.clamp_min(1e-8).log()).sum((-1,-2,-3))/c.sum((-1,-2,-3))
