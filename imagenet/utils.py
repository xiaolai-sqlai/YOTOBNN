import os
import sys
import shutil
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.nn.modules import loss


class CrossEntropyLabelSmooth(nn.Module):
  def __init__(self, num_classes, epsilon=0.1):
    super(CrossEntropyLabelSmooth, self).__init__()
    self.num_classes = num_classes
    self.epsilon = epsilon

  def forward(self, input, target):
    log_prob = F.log_softmax(input, dim=1)
    target = torch.zeros_like(log_prob).scatter_(1, target.reshape(-1, 1), 1)
    target = (1 - self.epsilon) * targets + self.epsilon / self.num_classes
    loss = (-target * log_prob).sum(1).mean()
    return loss

class KDLoss(loss._Loss):
    def forward(self, model_output, real_output, target=None):
        model_output_log_prob = F.log_softmax(model_output, dim=1)
        real_output_soft = F.softmax(real_output, dim=1)

        loss = F.kl_div(model_output_log_prob, real_output_soft, reduction="none").sum(1).mean()
        if target is not None:
            loss_ce = F.cross_entropy(model_output, target)
            loss = 0.5 * loss + 0.5 * loss_ce
        return loss

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


def save_checkpoint(state, is_best, save):
    if not os.path.exists(save):
        os.makedirs(save)
    filename = os.path.join(save, 'checkpoint.pth.tar')
    torch.save(state, filename)
    if is_best:
        best_filename = os.path.join(save, 'model_best.pth.tar')
        shutil.copyfile(filename, best_filename)


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res
