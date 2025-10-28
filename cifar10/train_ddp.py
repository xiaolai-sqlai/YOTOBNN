import os
import math
import datetime
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.utils
import torch.utils.data.distributed

from birealnet import birealnet18
from resnet import resnet20
from vgg import vgg_small

from torchvision import transforms, datasets
from utils import CrossEntropyLabelSmooth, AverageMeter, save_checkpoint, accuracy


class SubsetRandomSampler(torch.utils.data.Sampler):
    r"""Samples elements randomly from a given list of indices, without replacement.

    Arguments:
        indices (sequence): a sequence of indices
    """

    def __init__(self, indices):
        self.epoch = 0
        self.indices = indices

    def __iter__(self):
        return (self.indices[i] for i in torch.randperm(len(self.indices)))

    def __len__(self):
        return len(self.indices)

    def set_epoch(self, epoch):
        self.epoch = epoch


def get_cifar10(data_path="./", batch_size=256, num_workers=0, local_rank=0):
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        # transforms.RandomErasing(scale=(0.02, 0.40), value=0.0),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    trainset = datasets.CIFAR10(root=data_path, train=True, download=True, transform=transform_train)
    trainsampler = torch.utils.data.DistributedSampler(trainset, num_replicas=torch.distributed.get_world_size(), rank=local_rank, shuffle=True)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, sampler=trainsampler, num_workers=num_workers, pin_memory=True, drop_last=True)

    testset = datasets.CIFAR10(root=data_path, train=False, download=True, transform=transform_test)
    indices = np.arange(local_rank, len(testset), torch.distributed.get_world_size())
    testsampler = SubsetRandomSampler(indices)
    testloader = torch.utils.data.DataLoader(testset, batch_size=100, sampler=testsampler, shuffle=False, num_workers=num_workers, pin_memory=True, drop_last=False)

    return trainloader, testloader


def str2bool(v):
    """
    Converts string to bool type; enables command line
    arguments in the format of '--arg1 true --arg2 false'
    """
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


parser = argparse.ArgumentParser("cifar10")
parser.add_argument('--amp', type=str2bool, default=False)
parser.add_argument('--batch_size', type=int, default=128, help='batch size')
parser.add_argument('--epochs', type=int, default=300, help='num of training epochs')
parser.add_argument('--warm_epochs', type=int, default=20, help='num of warm epochs')
parser.add_argument('--learning_rate', type=float, default=0.1, help='init learning rate')
parser.add_argument('--alpha1', type=float, default=0.10, help='alpha for activation STE')
parser.add_argument('--alpha2', type=float, default=0.10, help='alpha for weight STE')
parser.add_argument('--beta1', type=float, default=1.00, help='beta for activation STE')
parser.add_argument('--beta2', type=float, default=1.00, help='beta for weight STE')
parser.add_argument('--weight_decay', type=float, default=5e-10, help='weight decay')
parser.add_argument('--save', type=str, default='./params', help='path for saving trained models')
parser.add_argument('--data_path', default='/mnt/yrfs/yanrong/pvc-80688cb9-3d14-45f4-9be0-f37238d68d83/benchmarks/cifar10/', metavar='DIR', help='path to dataset')

parser.add_argument('--label_smooth', type=float, default=0.1, help='label smoothing')
parser.add_argument('--num_workers', default=4, type=int, metavar='N', help='number of data loading workers (default: 4)')
parser.add_argument('--seed', type=int, default="637", help='random seed')

parser.add_argument('--model', type=str, default='birealnet18')
parser.add_argument('--bin_act', type=str2bool, default=True)

if (torch.__version__).startswith('2.'):
    parser.add_argument("--local-rank", type=int, required=True, help='local rank for DistributedDataParallel')
else:
    parser.add_argument("--local_rank", type=int, required=True, help='local rank for DistributedDataParallel')


def main():
    args = parser.parse_args()
    if args.local_rank == 0:
        if not os.path.exists(args.save):
            os.mkdir(args.save)

    world_size = int(os.environ['WORLD_SIZE'])
    args.world_size = world_size
    print("RANK and WORLD_SIZE in environ: {}/{}".format(args.local_rank, world_size))

    torch.cuda.set_device(args.local_rank)
    torch.distributed.init_process_group(backend='nccl', init_method='env://', world_size=world_size, rank=args.local_rank)
    torch.distributed.barrier()

    seed = args.seed + args.local_rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled=True

    if args.local_rank == 0:
        print(args)

    if args.model == "birealnet18":
        model = birealnet18(bin_act=args.bin_act)
    elif args.model == "resnet20":
        model = resnet20(bin_act=args.bin_act)
    elif args.model == "vgg_small":
        model = vgg_small(bin_act=args.bin_act)

    model = nn.parallel.DistributedDataParallel(model.cuda(), device_ids=[args.local_rank], output_device=args.local_rank)
    if args.local_rank == 0:
        print(model)

    criterion = CrossEntropyLabelSmooth(10, args.label_smooth).cuda()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    if args.amp:
        args.scaler = torch.cuda.amp.GradScaler()

    start_epoch = 1
    best_top1_acc= 0
    
    train_loader, val_loader = get_cifar10(args.data_path, args.batch_size, args.num_workers, args.local_rank)

    # train the model
    epoch = start_epoch
    while epoch < args.epochs:
        train(epoch,  train_loader, model, criterion, optimizer, args)
        valid_top1_acc = validate(val_loader, model, criterion, args)

        is_best = False
        if valid_top1_acc > best_top1_acc:
            best_top1_acc = valid_top1_acc
            is_best = True

        if args.local_rank == 0:
            save_checkpoint({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'best_top1_acc': best_top1_acc,
                'optimizer' : optimizer.state_dict(),
                }, is_best, args.save)
          
        epoch += 1

    if args.local_rank == 0:
        print('best val acc1 = {}'.format(best_top1_acc))


def train(epoch, train_loader, model, criterion, optimizer, args):
    losses = AverageMeter('Loss', ':.4e')
    prev_time = datetime.datetime.now()

    model.train()

    remain = 1 - epoch / args.epochs
    alpha1 = remain * args.alpha1
    alpha2 = remain * args.alpha2
    beta1 = 1 + (1 - remain) * (args.beta1 - 1)
    beta2 = 1 + (1 - remain) * (args.beta2 - 1)

    for param_group in optimizer.param_groups:
        if epoch <= args.warm_epochs:
            cur_lr = args.learning_rate * epoch / args.warm_epochs
            cur_wd = args.weight_decay * epoch / args.warm_epochs
        else:
            cur_lr = args.learning_rate * (0.5 * math.cos(math.pi * (epoch - args.warm_epochs) / (args.epochs - args.warm_epochs)) + 0.5)
            cur_wd = args.weight_decay * (0.5 * math.cos(math.pi * (epoch - args.warm_epochs) / (args.epochs - args.warm_epochs)) + 0.5)

        param_group['lr'] = cur_lr
        param_group['weight_decay'] = cur_wd

    if args.local_rank == 0:
        print('epoch: %d, learning_rate: %e, weight_decay: %e, alpha1: %e, alpha2: %e, beta1: %e, beta2: %e' % (epoch, cur_lr, cur_wd, alpha1, alpha2, beta1, beta2))

    for inputs, target in train_loader:
        optimizer.zero_grad()

        inputs = inputs.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)
        alpha1 = torch.tensor([alpha1]).cuda().float()
        alpha2 = torch.tensor([alpha2]).cuda().float()
        beta1 = torch.tensor([beta1]).cuda().float()
        beta2 = torch.tensor([beta2]).cuda().float()

        if args.amp:
            with torch.cuda.amp.autocast():
                logits = model(inputs, alpha1, alpha2, beta1, beta2)
                loss = criterion(logits, target)
            args.scaler.scale(loss).backward()
            args.scaler.step(optimizer)
            args.scaler.update()
        else:
            with torch.set_grad_enabled(True):
                logits = model(inputs, alpha1, alpha2, beta1, beta2)
                loss = criterion(logits, target)
            loss.backward()
            optimizer.step()

        losses.update(loss.item(), inputs.shape[0])   #accumulated loss

    if args.local_rank == 0:
        cur_time = datetime.datetime.now()
        h, remainder = divmod((cur_time - prev_time).seconds, 3600)
        m, s = divmod(remainder, 60)
        time_str = "Time %02d:%02d:%02d" % (h, m, s)
        print('time: {time}, loss {losses.avg:.6f}'.format(time=time_str, losses=losses))


def validate(val_loader, model, criterion, args):
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    prev_time = datetime.datetime.now()

    # switch to evaluation mode
    model.eval()
    with torch.no_grad():
        for inputs, target in val_loader:
            inputs = inputs.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)

            # compute output
            with torch.set_grad_enabled(False):
                logits = model(inputs)
            loss = criterion(logits, target)

            # measure accuracy and record loss
            pred1, pred5 = accuracy(logits, target, topk=(1, 5))

            loss = reduce_tensor(loss)
            pred1 = reduce_tensor(pred1)
            pred5 = reduce_tensor(pred5)

            n = inputs.shape[0]
            losses.update(loss.item(), n)
            top1.update(pred1[0], n)
            top5.update(pred5[0], n)

        if args.local_rank == 0:
            cur_time = datetime.datetime.now()
            h, remainder = divmod((cur_time - prev_time).seconds, 3600)
            m, s = divmod(remainder, 60)
            time_str = "Time %02d:%02d:%02d" % (h, m, s)
            print('time: {time}, acc@1 {top1.avg:.3f} acc@5 {top5.avg:.3f}'.format(time=time_str, top1=top1, top5=top5))
    return top1.avg


def reduce_tensor(tensor):
    rt = tensor.clone()
    torch.distributed.all_reduce(rt, op=torch.distributed.ReduceOp.SUM)
    rt /= torch.distributed.get_world_size()
    return rt


if __name__ == '__main__':
    main()

