import torch
import torch.nn as nn
import torch.utils.model_zoo as model_zoo
import torch.nn.functional as F
import math


class IBN(nn.Module):
    def __init__(self, planes):
        super(IBN, self).__init__()
        self.IN = nn.InstanceNorm2d(planes//2, affine=True)
        self.BN = nn.BatchNorm2d(planes//2)
    
    def forward(self, x):
        out1, out2 = torch.chunk(x, chunks=2, dim=1)
        out1 = self.IN(out1)
        out2 = self.BN(out2)
        out = torch.cat((out1, out2), 1)
        return out


class SE(nn.Module):
    def __init__(self, dim, ratio=8):
        super().__init__()
        hidden_dim = max(8, dim // ratio)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden_dim, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, dim, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.se(x)


def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, padding=0, bias=False)


class BinaryActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, alpha, beta):
        ctx.save_for_backward(input, alpha, beta)
        out = torch.sign(input)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        input, alpha, beta = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad_input[input.ge(1/beta)] = grad_input[input.ge(1/beta)] * alpha
        grad_input[input.le(-1/beta)] = grad_input[input.le(-1/beta)] * alpha
        grad_input[input.lt(1/beta) * input.gt(-1/beta)] = grad_input[input.lt(1/beta) * input.gt(-1/beta)] * beta
        return grad_input, None, None


class BinarizeF(torch.autograd.Function):
    @staticmethod
    def forward(cxt, input):
        output = input.new(input.size())
        output[input >= 0] = 1
        output[input < 0] = -1
        return output

    @staticmethod
    def backward(cxt, grad_output):
        grad_input = grad_output.clone()
        return grad_input


class BinaryTanh(nn.Module):
    def __init__(self):
        super(BinaryTanh, self).__init__()
        self.hardtanh = nn.Hardtanh()

    def forward(self, input):
        output = self.hardtanh(input)
        output = BinarizeF.apply(output)
        return output


class AdaBinaryTanh(nn.Module):
    def __init__(self):
        super(AdaBinaryTanh, self).__init__()
        self.hardtanh = nn.Hardtanh()

    def forward(self, weight):
        beta_w = weight.mean((1, 2, 3), keepdim=True)
        alpha_w = weight.std((1, 2, 3), keepdim=True) + 1e-6
        w_norm = (weight - beta_w) / alpha_w
        output = self.hardtanh(w_norm)
        output = BinarizeF.apply(output) * alpha_w + beta_w
        return output


class LearnableBias(nn.Module):
    def __init__(self, dim):
        super(LearnableBias, self).__init__()
        self.bias = nn.Parameter(torch.zeros(1, dim, 1,1), requires_grad=True)

    def forward(self, x):
        out = x + self.bias.expand_as(x)
        return out

class HardBinaryConv(nn.Module):
    def __init__(self, in_chn, out_chn, kernel_size=3, stride=1, bin_weight=True, ste="ste"):
        super(HardBinaryConv, self).__init__()
        self.bin_weight = bin_weight
        self.ste = ste
        self.kernel_size = kernel_size
        self.stride = stride
        self.number_of_weights = in_chn * out_chn * kernel_size * kernel_size
        self.shape = (out_chn, in_chn, kernel_size, kernel_size)
        self.weight = nn.Parameter(torch.rand((self.shape)) * 0.001, requires_grad=True)
        if ste == "adaste":
            self.bin = BinaryTanh()
        elif ste == "adabin":
            self.bin = AdaBinaryTanh()
        elif ste == "reste":
            self.t = nn.Parameter(torch.tensor(1.5), requires_grad=False)
            self.o = nn.Parameter(torch.tensor(1.0), requires_grad=False)

    def forward(self, x, alpha, beta):
        if self.bin_weight:
            if self.ste == "ste" or self.ste == "gste":
                binary_weights = BinaryActivation().apply(self.weight, alpha, beta)
            elif self.ste == "adaste" or self.ste == "adabin":
                binary_weights = self.bin(self.weight)
            elif self.ste == "reste":
                binary_weights = Binary_ReSTE.apply(self.weight, self.t, self.o)
            return F.conv2d(x, binary_weights, stride=self.stride, padding=self.kernel_size//2)
        else:
            return F.conv2d(x, self.weight, stride=self.stride, padding=self.kernel_size//2)


class Binary_ReSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, t, o):
        ctx.save_for_backward(input, t, o)
        out = torch.sign(input)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        input, t, o = ctx.saved_tensors

        interval = 0.1

        tmp = torch.zeros_like(input)
        mask1 = (input <= t) & (input > interval)
        tmp[mask1] = (1 / o) * torch.pow(input[mask1], (1 - o) / o)
        mask2 = (input >= -t) & (input < -interval)
        tmp[mask2] = (1 / o) * torch.pow(-input[mask2], (1 - o) / o)
        tmp[(input <= interval) & (input >= 0)] = approximate_function(interval, o) / interval
        tmp[(input <= 0) & (input >= -interval)] = -approximate_function(-interval, o) / interval

        # calculate the final gradient
        grad_input = tmp * grad_output.clone()

        return grad_input, None, None


def approximate_function(x, o):
    if x >= 0:
        return math.pow(x, 1 / o)
    else:
        return -math.pow(-x, 1 / o)


class BottleNeck(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None, bin_weight=True, bin_act=True, use_ibn=False, use_se=False, ste="ste"):
        super(BottleNeck, self).__init__()
        self.bin_act = bin_act
        if bin_act:
            self.binary_activation_v1 = BinaryActivation()
            self.binary_activation_v2 = BinaryActivation()
            self.binary_activation_v3 = BinaryActivation()

        self.move0 = LearnableBias(inplanes)

        self.binary_conv_v1 = HardBinaryConv(inplanes, planes//4, kernel_size=1, stride=1, bin_weight=bin_weight, ste=ste)
        self.bn1 = IBN(planes//4) if use_ibn else nn.BatchNorm2d(planes//4)
        self.prelu1 = nn.PReLU(planes//4)
        self.move1 = LearnableBias(planes//4)

        self.binary_conv_v2 = HardBinaryConv(planes//4, planes//4, kernel_size=3, stride=stride, bin_weight=bin_weight, ste=ste)
        self.bn2 = nn.BatchNorm2d(planes//4)
        self.prelu2 = nn.PReLU(planes//4)
        self.move2 = LearnableBias(planes//4)

        self.binary_conv_v3 = HardBinaryConv(planes//4, planes, kernel_size=1, stride=1, bin_weight=bin_weight, ste=ste)
        self.bn3 = nn.BatchNorm2d(planes)
        self.move3 = LearnableBias(planes)

        self.prelu3 = nn.PReLU(planes)
        self.move4 = LearnableBias(planes)

        self.downsample = downsample
        self.stride = stride
        self.use_se = use_se
        if self.use_se:
            self.se = SE(planes)

    def forward(self, x, alpha1, alpha2, beta1, beta2):
        residual = x

        out = self.move0(x)
        if self.bin_act:
            out = self.binary_activation_v1.apply(out, alpha1, beta1)
        out = self.binary_conv_v1(out, alpha2, beta2)
        out = self.bn1(out)
        out = self.prelu1(out)
        out = self.move1(out)

        if self.bin_act:
            out = self.binary_activation_v2.apply(out, alpha1, beta1)
        out = self.binary_conv_v2(out, alpha2, beta2)
        out = self.bn2(out)
        out = self.prelu2(out)
        out = self.move2(out)

        if self.bin_act:
            out = self.binary_activation_v3.apply(out, alpha1, beta1)
        out = self.binary_conv_v3(out, alpha2, beta2)
        out = self.bn3(out)
        if self.use_se:
            out = self.se(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.move3(out)
        out = self.prelu3(out)
        out = self.move4(out)

        return out


class BasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None, bin_weight=True, bin_act=True, ste="ste"):
        super(BasicBlock, self).__init__()
        self.bin_act = bin_act

        self.move0 = LearnableBias(inplanes)
        self.binary_activation = BinaryActivation()
        self.binary_conv = HardBinaryConv(inplanes, planes, kernel_size=3, stride=stride, bin_weight=bin_weight, ste=ste)
        self.bn1 = nn.BatchNorm2d(planes)
        self.move1 = LearnableBias(planes)
        self.prelu = nn.PReLU(planes)
        self.move2 = LearnableBias(planes)

        self.downsample = downsample
        self.stride = stride

    def forward(self, x, alpha1, alpha2, beta1, beta2):
        residual = x

        out = self.move0(x)
        if self.bin_act:
            out = self.binary_activation.apply(out, alpha1, beta1)
        out = self.binary_conv(out, alpha2, beta2)
        out = self.bn1(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.move1(out)
        out = self.prelu(out)
        out = self.move2(out)

        return out

class BiRealNet(nn.Module):

    def __init__(self, block, layers, planes=64, num_classes=1000, zero_init_residual=False, bin_weight=True, bin_act=True, use_ibn=False, use_se=False, ste="ste"):
        super(BiRealNet, self).__init__()
        self.bin_weight = bin_weight
        self.bin_act = bin_act
        self.use_ibn = use_ibn
        self.use_se = use_se
        self.ste = ste
        self.inplanes = 64

        self.stem = nn.Sequential(
            nn.Conv2d(3, self.inplanes//4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.inplanes//4),
            nn.PReLU(self.inplanes//4),
            nn.Conv2d(self.inplanes//4, self.inplanes//2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(self.inplanes//2),
            nn.PReLU(self.inplanes//2),
            nn.Conv2d(self.inplanes//2, self.inplanes, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.inplanes),
            nn.PReLU(self.inplanes),
        )
        self.layer1 = self._make_layer(block, planes*1, layers[0])
        self.layer2 = self._make_layer(block, planes*2, layers[1], stride=2)
        self.layer3 = self._make_layer(block, planes*4, layers[2], stride=2)
        self.layer4 = self._make_layer(block, planes*8, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(planes*8, num_classes)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.AvgPool2d(kernel_size=3, stride=stride, padding=1),
                conv1x1(self.inplanes, planes),
                nn.BatchNorm2d(planes),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, bin_weight=self.bin_weight, bin_act=self.bin_act, use_ibn=self.use_ibn, use_se=self.use_se, ste=self.ste))
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, bin_weight=self.bin_weight, bin_act=self.bin_act, use_ibn=self.use_ibn, use_se=self.use_se, ste=self.ste))

        return nn.Sequential(*layers)

    def forward(self, x, alpha1=None, alpha2=None, beta1=None, beta2=None):
        x = self.stem(x)

        for l in self.layer1:
            x = l(x, alpha1, alpha2, beta1, beta2)

        for l in self.layer2:
            x = l(x, alpha1, alpha2, beta1, beta2)

        for l in self.layer3:
            x = l(x, alpha1, alpha2, beta1, beta2)

        for l in self.layer4:
            x = l(x, alpha1, alpha2, beta1, beta2)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

def birealnet18(pretrained=False, **kwargs):
    """Constructs a BiRealNet-18 model. """
    model = BiRealNet(BasicBlock, [4, 4, 4, 4], planes=64, **kwargs)
    return model


def birealnet34(pretrained=False, **kwargs):
    """Constructs a BiRealNet-34 model. """
    model = BiRealNet(BasicBlock, [6, 8, 12, 6], planes=64, **kwargs)
    return model

def birealnet50(pretrained=False, **kwargs):
    """Constructs a BiRealNet-50 model. """
    model = BiRealNet(BottleNeck, [3, 4, 6, 3], planes=256, **kwargs)
    return model

def birealnet101(pretrained=False, **kwargs):
    """Constructs a BiRealNet-50 model. """
    model = BiRealNet(BottleNeck, [3, 4, 23, 3], planes=256, **kwargs)
    return model
