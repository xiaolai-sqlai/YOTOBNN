from __future__ import division

import argparse, datetime, os, math, copy, random
import numpy as np
import cv2

from cv2_transform import transforms
from torch.utils.data import DataLoader
import torch
from torch import nn

from network.tripletloss import TripletLoss
from data_read import ImageFolder, ImageFolderVehicleID, ImageFolderUniversity, ImageFolderCar196, ImageFolderCub200, ImageFolderSOP, ImageFolderDeepFashioin, ImageFolderPDukeMTMC
from thop import profile, clever_format
import utils

from network.dbn import DBN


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

# CLI
parser = argparse.ArgumentParser(description='Train a model for image classification.')
parser.add_argument('--amp', type=str2bool, default=False)
parser.add_argument('--img-height', type=int, default=384,
                    help='the height of image for input')
parser.add_argument('--img-width', type=int, default=128,
                    help='the width of image for input')
parser.add_argument('--batch-size', type=int, default=128,
                    help='training batch size per device (CPU/GPU).')
parser.add_argument('--num-workers', type=int, default=4,
                    help='the number of workers for data loader')
parser.add_argument('--dataset-root', type=str, default="/data/laishenqi/dataset",
                    help='the number of workers for data loader')
parser.add_argument('--dataset', type=str, default="market1501",
                    help='the number of workers for data loader, market1501, dukemtmc, npdetected, nplabeled, msmt17, veri776, vehicleid, university1652, car196, cub200, occluded_duke')
parser.add_argument('--instance-num', type=int, default=4)
parser.add_argument('--net', type=str, default="small", help="small,large")
parser.add_argument('--stride', type=int, default=1)
parser.add_argument('--num-part', type=int, default=2)
parser.add_argument('--feat-num', type=int, default=0)
parser.add_argument('--drop-path', type=float, default=0.0)
parser.add_argument('--std', type=float, default=0.1, help="std to init the weight and bias in batch norm")
parser.add_argument('--freeze', type=str, default="", help="stem,layer1,layer2,layer3")
parser.add_argument('--triplet-weight', type=float, default=1.0)
parser.add_argument('--norm', type=str2bool, default=True)
parser.add_argument('--gpus', type=str, default="0,1", help='number of gpus to use.')
parser.add_argument('--epochs', type=str, default="5,75")
parser.add_argument('--lr', type=float, default=2.0e-3, help='learning rate. default is 2.0e-3.')
parser.add_argument('--wd', type=float, default=5.0e-4)
parser.add_argument('--seed', type=int, default=613, help='random seed to use. Default=613.')
parser.add_argument('--lr-decay', type=int, default=0.1)
parser.add_argument('--erasing', type=float, default=0.0)
parser.add_argument('--ema-ratio', type=float, default=1.0)
parser.add_argument('--ema-extra', type=int, default=0)
parser.add_argument('--alpha1', type=float, default=0.0)
parser.add_argument('--alpha2', type=float, default=0.0)
parser.add_argument('--beta1', type=float, default=1.0)
parser.add_argument('--beta2', type=float, default=1.0)


def get_data_iters(batch_size):
    transform_train = transforms.Compose([
        transforms.Resize((opt.img_height, opt.img_width)),
        transforms.Pad(padding=8, padding_mode='symmetric'),
        transforms.RandomCrop((opt.img_height, opt.img_width)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    if opt.dataset == "market1501":
        path = "Market-1501-v15.09.15/bounding_box_train"
        train_imgs = ImageFolder(db_path=os.path.join(opt.dataset_root, path), transform=transform_train, instance_num=opt.instance_num)
    elif opt.dataset == "dukemtmc":
        path = "DukeMTMC-reID/bounding_box_train"
        train_imgs = ImageFolder(db_path=os.path.join(opt.dataset_root, path), transform=transform_train, instance_num=opt.instance_num)
    elif opt.dataset == "npdetected":
        path = "cuhk03-np/detected/bounding_box_train"
        train_imgs = ImageFolder(db_path=os.path.join(opt.dataset_root, path), transform=transform_train, instance_num=opt.instance_num)
    elif opt.dataset == "nplabeled":
        path = "cuhk03-np/labeled/bounding_box_train"
        train_imgs = ImageFolder(db_path=os.path.join(opt.dataset_root, path), transform=transform_train, instance_num=opt.instance_num)
    elif opt.dataset == "msmt17":
        path = "MSMT17/bounding_box_train"
        train_imgs = ImageFolder(db_path=os.path.join(opt.dataset_root, path), transform=transform_train, instance_num=opt.instance_num)
    elif opt.dataset == "veri776":
        path = "VeRi/image_train"
        train_imgs = ImageFolder(db_path=os.path.join(opt.dataset_root, path), transform=transform_train, instance_num=opt.instance_num)
    elif opt.dataset == "vehicleid":
        path = "VehicleID_V1.0"
        train_imgs = ImageFolderVehicleID(db_path=os.path.join(opt.dataset_root, path), transform=transform_train, instance_num=opt.instance_num)
        train_imgs = ImageFolderCar196(db_path=os.path.join(opt.dataset_root, path), transform=transform_dml, instance_num=opt.instance_num)

    train_data = DataLoader(train_imgs, batch_size, shuffle=False, drop_last=True, num_workers=opt.num_workers, pin_memory=True)

    return train_data


def adjust_lr(epoch, epochs, opt):
    stop_epoch = int(epochs[1] * opt.ema_ratio)
    minlr = opt.lr * 0.01
    dlr = (opt.lr - minlr) / epochs[0]
    if epoch <= epochs[0]:
        lr = minlr + dlr * epoch

    if epoch >= epochs[0] and epoch <= stop_epoch:
        lr = 0.5 * opt.lr * (math.cos(math.pi * (epoch - epochs[0]) / (epochs[1] - epochs[0])) + 1)

    if epoch >= stop_epoch:
        lr = 0.5 * opt.lr * (math.cos(math.pi * (stop_epoch - epochs[0]) / (epochs[1] - epochs[0])) + 1)
    return lr

def main(net, batch_size, epochs, opt):
    net_list = []
    net = nn.DataParallel(net)
    net.cuda()

    train_data = get_data_iters(batch_size)
    trainer = torch.optim.SGD(params=net.parameters(), lr=opt.lr, momentum=0.9, weight_decay=opt.wd, nesterov=True)

    if len(opt.freeze) > 0:
        for name, param in net.named_parameters():
            for l in opt.freeze.split(","):
                if l in name:
                    param.requires_grad = False

    prev_time = datetime.datetime.now()
    criterion1 = nn.CrossEntropyLoss().cuda()
    criterion2 = TripletLoss(norm=opt.norm).cuda()
    for epoch in range(1, epochs[1] + opt.ema_extra + 1):
        net.train()

        _loss = 0.
        length = len(train_data)
        lr = adjust_lr(epoch, epochs, opt)
        for param_group in trainer.param_groups:
            param_group['lr'] = lr
        trainer.defaults['lr'] = lr

        remain = 1 - min(epoch / int(epochs[1] * opt.ema_ratio), 1.0)
        alpha1 = remain * opt.alpha1
        alpha2 = remain * opt.alpha2
        beta1 = 1 + (1 - remain) * (opt.beta1 - 1)
        beta2 = 1 + (1 - remain) * (opt.beta2 - 1)

        print("Activation, alpah {:.4f}, beta {:.4f}".format(alpha1, beta1))
        print("Weight, alpha {:.4f} beta {:.4f}".format(alpha2, beta2))

        train_data.dataset.shuffle_items()
        for data, label in train_data:
            data_list = data.cuda(non_blocking=True)
            label_list = label.cuda(non_blocking=True)
            alpha1 = torch.tensor([alpha1]).cuda().float()
            alpha2 = torch.tensor([alpha2]).cuda().float()
            beta1 = torch.tensor([beta1]).cuda().float()
            beta2 = torch.tensor([beta2]).cuda().float()
            trainer.zero_grad()
            losses = []
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                outputs, features = net(data_list, alpha1, alpha2, beta1, beta2)
                weight = 0
                for idx, output in enumerate(outputs):
                    weight += 1
                    losses.append(1 * criterion1(output, label_list))
                if opt.triplet_weight > 0:
                    for feature in features:
                        weight += opt.triplet_weight
                        losses.append(opt.triplet_weight * criterion2(feature, label_list))
                loss = sum(losses) / weight
            loss.backward()
            trainer.step()

            loss = loss.detach().sum().cpu().numpy()
            if np.isnan(loss):
                return False
            if not np.isinf(loss):
                _loss += loss
            else:
                length -= batch_size

        cur_time = datetime.datetime.now()
        h, remainder = divmod((cur_time - prev_time).seconds, 3600)
        m, s = divmod(remainder, 60)
        time_str = "Time %02d:%02d:%02d" % (h, m, s)
        __loss = _loss/length

        epoch_str = "Epoch {}. Train loss: {:.5f}, ".format(epoch, __loss)

        prev_time = cur_time
        print(epoch_str + time_str + ', lr: {:.8f}'.format(trainer.defaults['lr']))

        if epoch >= int(epochs[1] * opt.ema_ratio) and opt.ema_ratio < 1:
            ema_net = DBN(num_classes=num_classes, num_parts=[1,opt.num_part], feat_num=opt.feat_num, std=opt.std, net=opt.net, erasing=opt.erasing, stride=opt.stride)
            ema_net.load_state_dict(net.module.state_dict())
            net_list.append(ema_net.eval().cpu())
            print("EMA checkpoint number", len(net_list))
            if epoch == (epochs[1] + opt.ema_extra):
                ema_net = utils.all_average(net_list)
                ema_net = utils.bn_update(train_data, ema_net)

    if not os.path.exists("params"):
        os.mkdir("params")

    if opt.ema_ratio == 1:
        torch.save(net.module.state_dict(), 'params/ema.pth')
    else:
        torch.save(ema_net.module.state_dict(), 'params/ema.pth')
    return True



if __name__ == '__main__':
    opt = parser.parse_args()
    print(opt)

    batch_size = opt.batch_size
    epochs = [int(i) for i in opt.epochs.split(',')]
    os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpus
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if opt.dataset == "market1501":
        num_classes = 751
    elif opt.dataset == "dukemtmc":
        num_classes = 702
    elif opt.dataset == "npdetected":
        num_classes = 767
    elif opt.dataset == "nplabeled":
        num_classes = 767
    elif opt.dataset == "msmt17":
        num_classes = 1041
    elif opt.dataset == "veri776":
        num_classes = 576
    elif opt.dataset == "vehicleid":
        num_classes = 13164

    net = DBN(num_classes=num_classes, num_parts=[1,opt.num_part], feat_num=opt.feat_num, std=opt.std, net=opt.net, erasing=opt.erasing, stride=opt.stride)
    print(net)
    main(net, batch_size, epochs, opt)
    for _ in range(5):
        os.system("python test_{}.py --net {} --img-height {} --img-width {} --batch-size 64 --gpus {} --dataset-root {} --num-part {} --feat-num {} --stride {}".format(opt.dataset, opt.net, opt.img_height, opt.img_width, opt.gpus, opt.dataset_root, opt.num_part, opt.feat_num, opt.stride))
        if not opt.dataset == "vehicleid":
            break
