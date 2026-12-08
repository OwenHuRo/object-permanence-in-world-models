import torch, transformers, inspect
from transformers import AutoModel, AutoVideoProcessor
print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))
name="facebook/vjepa2-vitl-fpc64-256"
m=AutoModel.from_pretrained(name, torch_dtype=torch.float16).cuda().eval()
print(type(m).__name__)
print(inspect.signature(m.forward))
x=torch.randn(1,16,3,256,256,device='cuda',dtype=torch.float16)
with torch.no_grad():
    o=m(pixel_values_videos=x)
for k,v in o.items():
    print(k, getattr(v,'shape',type(v)))
    if hasattr(v,'items'):
        for k2,v2 in v.items(): print('   ',k2,getattr(v2,'shape',v2))
# context/target masks: tokens per frame-pair = 256, 8 time steps
N=8*256
ctx=[torch.arange(0,4*256,device='cuda').unsqueeze(0)]
tgt=[torch.arange(4*256,N,device='cuda').unsqueeze(0)]
with torch.no_grad():
    o=m(pixel_values_videos=x, context_mask=ctx, target_mask=tgt)
print('pred', o.predictor_output.last_hidden_state.shape, getattr(o.predictor_output,'target_hidden_state',None).shape)
print(m.config)
