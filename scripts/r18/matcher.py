"""R18: signed patch matching and bounded, correlation-aware depth-target updates."""
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SAMPLES=4096
# One Gauss-Newton step in a scaled coordinate. Both offsets move the
# center by <=1.2px to first order, and by <=0.4 percent in axial depth.
def unit(patch):
    v=patch-patch.mean(dim=-1,keepdim=True)
    return v/v.norm(dim=-1,keepdim=True).clamp_min(1e-6),v.square().mean(-1).sqrt()

def normalized_xy(q,w,h):
    return q*q.new_tensor((2./(w-1),2./(h-1)))-1.

def moment_weight(a,b,c):
    # a=E[e_p²], b=E[e_m²], c=E[e_p e_m]. No zero-bias assumption.
    den=a+b-2*c
    return 0. if den<=1e-12 else max(0.,min(1.,(a-c)/den))

class Match:
    def __init__(self,cache,neighbors,device='cuda'):
        self.meta=json.loads((cache/'cache.json').read_text())
        self.neighbors=neighbors
        self.names=[r['view'] for r in self.meta['views']]
        self.view={}
        for i,n in enumerate(self.names):
            with np.load(cache/f'view_{i:02d}.npz') as v:
                def take(k):
                    return torch.as_tensor(v[k],device=device,dtype=torch.float32)
                d=take('depth')
                self.h,self.w=d.shape
                im=Path(self.meta['source'])/'images'/(n+'.png')
                with Image.open(im) as img:
                    grey=np.asarray(img.convert('L').resize((self.w,self.h),Image.Resampling.BILINEAR),np.float32)/255.
                self.view[n]=dict(img=torch.as_tensor(grey,device=device),d=d,k=take('K'),pose=take('world_to_camera'),
                                  normal=take('normal_prior'),opacity=take('opacity'))
        grid=torch.arange(-2,3,device=device)
        offsets=torch.cartesian_prod(grid,grid)
        self.offs=offsets[torch.argsort(offsets.sum(1)%2)]
        self.center=int(torch.where(self.offs.abs().sum(1)==0)[0].item())
        self.ranks=torch.tensor([-1.,0.,1.],device=device)
        self.rel={}
        for n,v in self.view.items():
            assert v['normal'].shape==(self.h,self.w,3)
            v['ki']=torch.linalg.inv(v['k'])
            for target in neighbors[n]:
                self.rel[n,target]=self.view[target]['pose']@torch.linalg.inv(v['pose'])

    @torch.no_grad()
    def pair(self,n,target,xy,d):
        src,dst=self.view[n],self.view[target]
        t=self.rel[n,target]
        h,w=self.h,self.w
        loc=xy[:,None,:]+self.offs[None]
        ix,iy=loc.unbind(2)
        sx,sy=ix.clamp(0,w-1),iy.clamp(0,h-1)
        valid=((ix>=0)&(ix<w)&(iy>=0)&(iy<h)).all(1)&(d>.01)&torch.isfinite(d)
        ray=F.pad(loc.float(),(0,1),value=1.)@src['ki'].T
        normal=src['normal'][xy[:,1],xy[:,0]]
        dot=(normal[:,None,:]*ray).sum(-1)
        valid &= (dot.abs().amin(1)>.12)
        scale=dot[:,self.center,None]/torch.where(dot.abs()>.01,dot,torch.ones_like(dot))
        valid &= ((scale>0.97)&(scale<1.03)).all(1)
        v=(ray*scale[...,None])@t[:3,:3].T
        k=dst['k']
        a=v@k.T
        b=t[:3,3]@k.T
        c=a[:,self.center]*d[:,None]+b
        # d(image)/d(depth) including principal point cancellation.
        ac=a[:,self.center]
        grad=(ac[:,:2]*c[:,2:]-c[:,:2]*ac[:,2:])/c[:,2:].square().clamp_min(1e-8)
        sensitivity=grad.norm(dim=-1)
        step=torch.minimum(.004*d,1.2/sensitivity.clamp_min(1e-6))
        valid &= (step*sensitivity>.20)
        z=d[:,None]+step[:,None]*self.ranks
        proj=a[:,None]*z[:,:,None,None]+b
        coord=proj[...,:2]/proj[...,2:].clamp_min(1e-6)
        uv=normalized_xy(coord,w,h)
        valid &= (proj[...,2].amin((1,2))>.01)&(uv.abs().amax((1,2,3))<.999)
        # Reject likely occlusion only. Uncertain or absent matches do not
        # delete the native propagation target.
        px,py=coord[:,1,self.center].round().long().T
        px,py=px.clamp(0,w-1),py.clamp(0,h-1)
        old=dst['d'][py,px]
        valid &= ~((dst['opacity'][py,px]>.9)&(old>0)&(c[:,2]>old*1.06))
        y=F.grid_sample(dst['img'][None,None],uv.reshape(1,-1,25,2),align_corners=True)[0,0].reshape(-1,3,25)
        x=src['img'][sy,sx]
        xf,tx=unit(x[:,:13])
        xv,tv=unit(x[:,13:])
        yf,ty=unit(y[:,:,:13])
        yv,tz=unit(y[:,:,13:])
        valid &= (tx>.018)&(tv>.018)&(ty.amin(1)>.018)&(tz.amin(1)>.018)
        r=yf[:,1]-xf
        j=(yf[:,2]-yf[:,0])*.5
        robust=(.15/r.abs().clamp_min(1e-6)).clamp(max=1.)
        info=(robust*j*j).sum(1)
        g=(robust*j*r).sum(1)
        u=(-g/(info+1e-5)).clamp(-1.,1.)
        before=(xf*yf[:,1]).sum(1)
        chk=(xv*yv[:,1]).sum(1)
        valid &= (before>.55)&(chk>.50)&(info>.006)&(u.abs()>.015)
        # Reproject the actual full step, not just its linearization.
        pp=a*(d+step*u)[:,None,None]+b
        u2=normalized_xy(pp[...,:2]/pp[...,2:].clamp_min(1e-6),w,h)
        trial=F.grid_sample(dst['img'][None,None],u2[None],align_corners=True)[0,0]
        fit=(unit(trial[:,:13])[0]*xf).sum(1)
        check=(unit(trial[:,13:])[0]*xv).sum(1)
        gain=fit-before
        predicted=-g*u-.5*info*u.square()
        valid &= (gain>.00025)&(check>chk+.0001)&(predicted>0)&(gain>=.10*predicted)
        valid &= torch.isfinite(u)&((fit+check) > 1.4)
        score=torch.where(valid,(gain+check-chk)*(fit+check),torch.zeros_like(d))
        # Split calibration by alignment quality before the update.
        bucket=((before+chk)>1.7).long()
        return torch.where(valid,step*u,torch.zeros_like(d)),score,bucket

    @torch.no_grad()
    def suggest(self,n,xy,d):
        neighbors=self.neighbors[n]
        delta=torch.zeros_like(d)
        key=torch.zeros_like(d,dtype=torch.long)
        best=torch.zeros_like(d)
        disagreement=torch.zeros_like(d,dtype=torch.bool)
        for target in neighbors:
            move,score,bin_id=self.pair(n,target,xy,d)
            disagreement |= (score>0)&(best>0)&(delta*move<0)
            keep=score>best
            delta=torch.where(keep,move,delta)
            key=torch.where(keep,bin_id,key)
            best=torch.maximum(score,best)
        return torch.where(disagreement,torch.zeros_like(delta),delta),key
