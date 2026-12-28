"""Validate physical units, occlusion decisions, and gradients with two layers."""
import argparse
import json
import resource
import time
from pathlib import Path

import torch

import geometry_core as g


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",choices=("cpu","cuda"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    device=torch.device(args.device)
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats()
    t0=time.monotonic()
    make=lambda a,**kwargs: torch.tensor(a,dtype=torch.float64,device=device,**kwargs)
    k=make([[800,0,300],[0,800,200],[0,0,1]])
    source=make(torch.eye(4).tolist())
    target=source.clone()
    target[0,3]=-50.0
    uv,z,valid=g.project(make([[300,200],[300,200]]),make([1000,500]),k,source,k,target)
    torch.testing.assert_close(uv,make([[260,200],[220,200]]))
    torch.testing.assert_close(z,make([1000,500]))
    assert valid.tolist()==[True,True]

    depth=make([[1001,1003],[1200,1000],[950,1010],[998,950],[1000,1000]])
    lower,upper=g.intervals(torch.full_like(depth,1000),(-.01,.01))
    valid=torch.tensor([[1,0],[1,0],[1,0],[1,1],[0,0]],dtype=torch.bool,device=device)
    states=g.classify(depth,lower,upper,2.,valid,valid,valid)
    expected=[[g.SUPPORTED,g.UNKNOWN],[g.OCCLUDED,g.UNKNOWN],[g.CONFLICT,g.UNKNOWN],
              [g.SUPPORTED,g.CONFLICT],[g.UNKNOWN,g.UNKNOWN]]
    assert states.tolist()==expected,states
    weights,ray=g.aggregate(states,.2)
    torch.testing.assert_close(weights,make([1,.2,0,.2,.2]).float())
    assert ray.tolist()==[[False,False],[False,False],[True,False],[False,False],[False,False]]
    fallback,fallback_rays=g.aggregate(states,.2,False)
    assert not fallback_rays.any()
    torch.testing.assert_close(fallback,make([1,.2,.2,1,.2]).float())
    weighted=g.propagated_loss(make([20,20]),make([10,10]),make([.2,0]),4.)
    torch.testing.assert_close(weighted,make(.4))

    layer_depth=make([[986,1040]],requires_grad=True)
    layer_weight=make([[.42,.35]],requires_grad=True)
    active=torch.ones(1,device=device,dtype=torch.bool)
    loss=g.free_space_loss(layer_depth,layer_weight,make([988]),active,4.)
    loss.backward()
    assert layer_depth.grad[0,0]<0 and layer_depth.grad[0,1]==0
    assert layer_weight.grad[0,0]>0 and layer_weight.grad[0,1]==0
    nominal=g.free_space_loss(make([[990,1050]]),make([[.5,.4]]),make([988]),active,4.)
    overstrict=g.free_space_loss(make([[990,1050]]),make([[.5,.4]]),make([1000]),active,4.)
    assert nominal==0 and overstrict>0
    limits=g.scene_equal_quantiles([[0]*1000,[.2]],(.05,.95))
    assert limits.tolist()==[0,.2]
    if device.type=="cuda":
        torch.cuda.synchronize()
    result={
        "diagnostic":"synthetic two-plane geometry validation",
        "device": torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU",
        "checks":["projection_mm","four_ray_states","paired_aggregation","weak_loss_normalization",
                  "front_depth_and_opacity_gradients","overstrict_lower_bound","equal_scene_quantiles"],
        "front_gradient_depth":layer_depth.grad.tolist(),"front_gradient_weight":layer_weight.grad.tolist(),
        "biased_lower_bound_loss":float(overstrict),"unbiased_front_loss":float(nominal),
        "gpu_peak_mib": torch.cuda.max_memory_reserved()//2**20 if device.type=="cuda" else None,
        "worker_peak_system_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        "seconds":time.monotonic()-t0,
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
