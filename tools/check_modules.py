from pathlib import Path
import sys, json
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
import app
import torch
from paper_core.swin import SwinTransformer
from paper_core.dynamic_weighting import DynamicWeightedLoss,dynamic_weighted_loss
from paper_core.obj_aux_loss import objectness_auxiliary_loss
from paper_core.kmnms import kmnms
torch.set_num_threads(4)
dev=app.device_from('auto');m=SwinTransformer(320,320,True).to(dev)
for h,w in [(80,80),(81,77)]:
    x=torch.randn(1,320,h,w,device=dev,requires_grad=True);y=m(x)
    assert y.shape==x.shape;y.square().mean().backward()
    assert torch.isfinite(x.grad).all()
weight=DynamicWeightedLoss();ls=[torch.tensor(v,requires_grad=True) for v in [2.,3.,.2]]
a=weight(*ls);assert torch.allclose(a,torch.tensor(2.6));a.backward()
assert torch.isfinite(weight.log_sigma.grad).all()
assert torch.allclose(a,dynamic_weighted_loss(*ls,*[torch.tensor(1.)]*3))
z=torch.zeros(1,2,4,requires_grad=True);fg=torch.tensor([[True,False]])
v=objectness_auxiliary_loss(z,fg)
assert torch.allclose(v,torch.nn.functional.binary_cross_entropy(torch.full((1,2),15/16),fg.float()))
v.backward();assert z.grad.abs().sum()>0
for flag in [True,False]:
    z=torch.randn(1,8,4,requires_grad=True);v=objectness_auxiliary_loss(z,torch.full((1,8),flag))
    v.backward();assert torch.isfinite(z.grad).all()
torch.manual_seed(3);p=torch.rand(100,2)*600;wh=torch.rand(100,2)*50
b=torch.cat((p,p+wh),1).contiguous();s=torch.rand(100);c=torch.arange(100)%4
result=kmnms(b,s,c,8,.2)
assert torch.isfinite(result[0]).all()
assert kmnms(b[:0],s[:0],c[:0],8,.2)[0].shape==(0,4)
native=R/'paper_core'/('kmnms_native.dll' if sys.platform=='win32' else 'libkmnms_native.so')
native_status='not built; Python backend tested'
if native.exists():
    from paper_core.kmnms_native import NativeKMNMS
    other=NativeKMNMS()(b,s,c,8,.2)
    assert all(torch.allclose(a,b,atol=2e-4) for a,b in zip(result,other))
    native_status='C++ / Python agreement passed'
app.write_json(R/'runs/module_check.json',{'status':'passed','device':str(dev),'native':native_status,
    'checks':['Swin forward/backward incl padding','three-loss formula','Lobj foreground/background gradients','KMNMS incl empty input']})
print('All module checks passed;',native_status)
