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
        self.shape = (out_chn, in_chn, kernel_size, kernel_size)
        self.weight = nn.Parameter(torch.rand((self.shape)) * 0.001, requires_grad=True)

    def forward(self, x, alpha, beta):
        if self.bin_act:
            binary_weights = BinaryActivation().apply(self.weight, alpha, beta)
            return F.conv2d(x, binary_weights, stride=self.stride, padding=self.padding)
        else:
            return F.conv2d(x, self.weight, stride=self.stride, padding=self.padding)


class VGG(nn.Module):
    def __init__(self, num_classes=10, bin_act=True):
        super(VGG, self).__init__()
        self.conv0 = nn.Conv2d(3, 128, kernel_size=3, padding=1, bias=False)
        self.bn0 = nn.BatchNorm2d(128)
        self.nonlinear0 = nn.PReLU(128)

        self.pooling = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        self.move1_0 = LearnableBias(128)
        self.conv1 = HardBinaryConv(128, 128, bin_act=bin_act)
        self.bn1 = nn.BatchNorm2d(128)
        self.move1_1 = LearnableBias(128)
        self.nonlinear1 = nn.PReLU(128)

        self.move2_0 = LearnableBias(128)
        self.conv2 = HardBinaryConv(128, 256, bin_act=bin_act)
        self.bn2 = nn.BatchNorm2d(256)
        self.move2_1 = LearnableBias(256)
        self.nonlinear2 = nn.PReLU(256)

        self.move3_0 = LearnableBias(256)
        self.conv3 = HardBinaryConv(256, 256, bin_act=bin_act)
        self.bn3 = nn.BatchNorm2d(256)
        self.move3_1 = LearnableBias(256)
        self.nonlinear3 = nn.PReLU(256)

        self.move4_0 = LearnableBias(256)
        self.conv4 = HardBinaryConv(256, 512, bin_act=bin_act)
        self.bn4 = nn.BatchNorm2d(512)
        self.move4_1 = LearnableBias(512)
        self.nonlinear4 = nn.PReLU(512)
        
        self.move5_0 = LearnableBias(512)
        self.conv5 = HardBinaryConv(512, 512, bin_act=bin_act)
        self.bn5 = nn.BatchNorm2d(512)
        self.move5_1 = LearnableBias(512)
        self.nonlinear5 = nn.PReLU(512)

        self.fc = nn.Linear(512*4*4, num_classes)


    def forward(self, x, alpha1=None, alpha2=None, beta1=None, beta2=None):
        x = self.conv0(x)
        x = self.bn0(x)
        x = self.nonlinear0(x)
        
        x = self.move1_0(x)
        x = BinaryActivation().apply(x, alpha1, beta1)
        x = self.conv1(x, alpha2, beta2)
        x = self.pooling(x)
        x = self.bn1(x)
        x = self.move1_1(x)
        x = self.nonlinear1(x)

        x = self.move2_0(x)
        x = BinaryActivation().apply(x, alpha1, beta1)
        x = self.conv2(x, alpha2, beta2)
        x = self.bn2(x)
        x = self.move2_1(x)
        x = self.nonlinear2(x)
        
        x = self.move3_0(x)
        x = BinaryActivation().apply(x, alpha1, beta1)
        x = self.conv3(x, alpha2, beta2)
        x = self.pooling(x)
        x = self.bn3(x)
        x = self.move3_1(x)
        x = self.nonlinear3(x)

        x = self.move4_0(x)
        x = BinaryActivation().apply(x, alpha1, beta1)
        x = self.conv4(x, alpha2, beta2)
        x = self.bn4(x)
        x = self.move4_1(x)
        x = self.nonlinear4(x)

        x = self.move5_0(x)
        x = BinaryActivation().apply(x, alpha1, beta1)
        x = self.conv5(x, alpha2, beta2)
        x = self.pooling(x)
        x = self.bn5(x)
        x = self.move5_1(x)
        x = self.nonlinear5(x)

        x = x.flatten(1)
        x = self.fc(x)
        return x

def vgg_small(**kwargs):
    model = VGG(**kwargs)
    return model

