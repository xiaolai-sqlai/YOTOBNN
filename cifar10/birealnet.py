import torch
import torch.nn as nn
import torch.nn.functional as F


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


class LearnableBias(nn.Module):
    def __init__(self, dim):
        super(LearnableBias, self).__init__()
        self.bias = nn.Parameter(torch.zeros(1, dim, 1,1), requires_grad=True)

    def forward(self, x):
        out = x + self.bias.expand_as(x)
        return out

class HardBinaryConv(nn.Module):
    def __init__(self, in_chn, out_chn, kernel_size=3, stride=1, padding=1, bin_act=True):
        super(HardBinaryConv, self).__init__()
        self.bin_act = bin_act
        self.stride = stride
        self.padding = padding
        self.number_of_weights = in_chn * out_chn * kernel_size * kernel_size
        self.shape = (out_chn, in_chn, kernel_size, kernel_size)
        self.weight = nn.Parameter(torch.rand((self.shape)) * 0.001, requires_grad=True)

    def forward(self, x, alpha, beta):
        if self.bin_act:
            binary_weights = BinaryActivation().apply(self.weight, alpha, beta)
            return F.conv2d(x, binary_weights, stride=self.stride, padding=self.padding)
        else:
            return F.conv2d(x, self.weight, stride=self.stride, padding=self.padding)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, bin_act=True):
        super(BasicBlock, self).__init__()

        self.move0 = LearnableBias(inplanes)
        self.binary_activation = BinaryActivation()
        self.binary_conv = HardBinaryConv(inplanes, planes, stride=stride, bin_act=bin_act)
        self.bn1 = nn.BatchNorm2d(planes)
        self.move1 = LearnableBias(planes)
        self.prelu = nn.PReLU(planes)

        self.downsample = downsample
        self.stride = stride

    def forward(self, x, alpha1, alpha2, beta1, beta2):
        residual = x

        out = self.move0(x)
        out = self.binary_activation.apply(out, alpha1, beta1)
        out = self.binary_conv(out, alpha2, beta2)
        out = self.bn1(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.move1(out)
        out = self.prelu(out)

        return out


class BiRealNet(nn.Module):
    def __init__(self, block, layers, num_classes=10, bin_act=True):
        super(BiRealNet, self).__init__()
        self.bin_act = bin_act
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.prelu1 = nn.PReLU(64)

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.bn2 = nn.BatchNorm1d(512)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.AvgPool2d(kernel_size=2, stride=stride),
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = nn.ModuleList()
        layers.append(block(self.inplanes, planes, stride, downsample, bin_act=self.bin_act))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, bin_act=self.bin_act))

        return layers

    def forward(self, x, alpha1=None, alpha2=None, beta1=None, beta2=None):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.prelu1(x)

        for l in self.layer1:
            x = l(x, alpha1, alpha2, beta1, beta2)
        
        for l in self.layer2:
            x = l(x, alpha1, alpha2, beta1, beta2)

        for l in self.layer3:
            x = l(x, alpha1, alpha2, beta1, beta2)

        for l in self.layer4:
            x = l(x, alpha1, alpha2, beta1, beta2)

        x = self.avgpool(x).flatten(1)
        x = self.bn2(x)
        x = self.fc(x)

        return x


def birealnet18(pretrained=False, **kwargs):
    """Constructs a BiRealNet-18 model. """
    model = BiRealNet(BasicBlock, [4, 4, 4, 4], **kwargs)
    return model
