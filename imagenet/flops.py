import torch, math
from thop import profile, clever_format
from birealnet import birealnet18, birealnet34, birealnet50

if __name__=="__main__":
    custom_ops = {}
    input = torch.randn(1, 3, 224, 224)

    # model = birealnet18()
    # model = birealnet34()
    model = birealnet50()
    
    model.eval()
    print(model)
    
    macs, params = profile(model, inputs=(input, ), custom_ops=custom_ops)
    macs, params = clever_format([macs, params], "%.3f")
    
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print('Flops:  ', macs)
    print('Params: ', params)

