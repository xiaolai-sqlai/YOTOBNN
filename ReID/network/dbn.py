from __future__ import absolute_import

import math
import random
import copy
import torch
from torch import nn
from torch.nn import init
import torch.nn.functional as F

from network.layer import BatchDrop, BatchErasing
from network.birealnet import birealnet50, birealnet101

class GlobalAvgPool2d(nn.Module):
    def __init__(self, p=1):
        super(GlobalAvgPool2d, self).__init__()
        self.p = p
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        out = x.pow(self.p)
        out = self.gap(out)
        return out.pow(1/self.p)


class GlobalMaxPool2d(nn.Module):
    def __init__(self, p=1):
        super(GlobalMaxPool2d, self).__init__()
        self.p = p
        self.gap = nn.AdaptiveMaxPool2d(1)

    def forward(self, x):
        out = x.pow(self.p)
        out = self.gap(out)
        return out.pow(1/self.p)


class DBN(nn.Module):
    def __init__(self, num_classes=751, num_parts=[1,2], feat_num=0, std=0.1, net="regnet_y_1_6gf", erasing=0.0, stride=1):
        super(DBN, self).__init__()
        self.num_parts = num_parts
        self.feat_num = feat_num
        if self.training:
            self.erasing = nn.Identity()
            if erasing > 0:
                self.erasing = BatchErasing(smax=erasing)

        model_name, act, weight, ste = net.split("_")
        if act.endswith("0"):
            bin_act=False
        else:
            bin_act=True
        if weight.endswith("0"):
            bin_weight=False
        else:
            bin_weight=True
        if model_name == "ibn-birealnet50":
            model = birealnet50(bin_weight=bin_weight, bin_act=bin_act, ste=ste, use_ibn=True)
            model_branch = birealnet50(bin_weight=bin_weight, bin_act=bin_act, ste=ste, use_ibn=True)
        if model_name == "ibn-birealnet101":
            model = birealnet101(bin_weight=bin_weight, bin_act=bin_act, ste=ste, use_ibn=True)
            model_branch = birealnet101(bin_weight=bin_weight, bin_act=bin_act, ste=ste, use_ibn=True)


        path = "pretrain/{}.pth".format(model_name)
        old_checkpoint = torch.load(path, "cpu")
        new_checkpoint = dict()
        for key in old_checkpoint.keys():
            if key.startswith("module."):
                new_checkpoint[key[7:]] = old_checkpoint[key]
            else:
                new_checkpoint[key] = old_checkpoint[key]
        model.load_state_dict(new_checkpoint, strict=False)
        model_branch.load_state_dict(new_checkpoint, strict=False)

        self.stem = model.stem
        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3

        model.layer4[0].binary_conv_v2.stride = (stride, stride)
        model.layer4[0].downsample[0].stride = (stride, stride)

        model_branch.layer4[0].binary_conv_v2.stride = (stride, stride)
        model_branch.layer4[0].downsample[0].stride = (stride, stride)

        self.branch_1 = model.layer4
        self.branch_2 = model_branch.layer4

        self.pool_list = nn.ModuleList()
        self.feat_list = nn.ModuleList()
        self.bn_list = nn.ModuleList()
        self.class_list = nn.ModuleList()

        for i in range(len(self.num_parts)):
            self.pool_list.append(GlobalAvgPool2d(p=2))
            if self.feat_num == 0:
                feat_num = 2048
                feat = nn.Identity()
            else:
                feat = nn.Linear(2048, feat_num, bias=False)
                init.kaiming_normal_(feat.weight)
            self.feat_list.append(feat)
            bn = nn.BatchNorm1d(feat_num)
            init.normal_(bn.weight, mean=1.0, std=std)
            init.normal_(bn.bias, mean=0.0, std=std)
            self.bn_list.append(bn)

            linear = nn.Linear(feat_num, num_classes, bias=False)
            init.normal_(linear.weight, std=0.001)
            self.class_list.append(linear)

        for i in range(sum(self.num_parts)):
            self.pool_list.append(GlobalMaxPool2d(p=1))
            if self.feat_num == 0:
                feat_num = 2048
                feat = nn.Identity()
            else:
                feat = nn.Linear(2048, feat_num, bias=False)
                init.kaiming_normal_(feat.weight)
            self.feat_list.append(feat)
            bn = nn.BatchNorm1d(feat_num)
            init.normal_(bn.weight, mean=1.0, std=std)
            init.normal_(bn.bias, mean=0.0, std=std)
            bn.bias.requires_grad = False
            self.bn_list.append(bn)

            linear = nn.Linear(feat_num, num_classes, bias=False)
            init.normal_(linear.weight, std=0.001)
            self.class_list.append(linear)

        self.feat_num = feat_num


    def forward(self, x, alpha1=None, alpha2=None, beta1=None, beta2=None):
        if self.training:
            x = self.erasing(x)

        x = self.stem(x)

        for l in self.layer1:
            x = l(x, alpha1, alpha2, beta1, beta2)

        for l in self.layer2:
            x = l(x, alpha1, alpha2, beta1, beta2)

        for l in self.layer3:
            x = l(x, alpha1, alpha2, beta1, beta2)

        x1 = x
        x2 = x
        for l in self.branch_1:
            x1 = l(x1, alpha1, alpha2, beta1, beta2)
        for l in self.branch_2:
            x2 = l(x2, alpha1, alpha2, beta1, beta2)

        x_chunk = [x1, x2, x1]
        x_chunk = x_chunk + list(torch.chunk(x2, chunks=self.num_parts[1], dim=2))

        pool_list = []
        feat_list = []
        bn_list = []
        class_list = []

        for i in range(len(self.num_parts)+sum(self.num_parts)):
            pool = self.pool_list[i](x_chunk[i]).flatten(1)
            pool_list.append(pool)
            feat = self.feat_list[i](pool)
            feat_list.append(feat)
            bn = self.bn_list[i](feat)
            bn_list.append(bn)
            feat_class = self.class_list[i](bn)
            class_list.append(feat_class)

        if self.training:
            return class_list, bn_list[:3]
        return bn_list,

