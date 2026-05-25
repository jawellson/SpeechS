# #!/usr/bin/env python

# # Created on 2018/12
# # Author: Kaituo XU
# # Edited by yoonsanghyu

# import os
# import argparse

# import torch

# from data import AudioDataLoader, AudioDataset
# from solver import Solver
# from dptnet import DPTNet


# parser = argparse.ArgumentParser(
#     "Dual-path transformer"
#     "with Permutation Invariant Training")
# # General config
# # Task related
# parser.add_argument('--train_dir', type=str, default='data/tr',
#                     help='directory including mix.json, s1.json and s2.json')
# parser.add_argument('--valid_dir', type=str, default='data/cv',
#                     help='directory including mix.json, s1.json and s2.json')
# parser.add_argument('--sample_rate', default=8000, type=int,
#                     help='Sample rate')
# parser.add_argument('--segment', default=4, type=float,
#                     help='Segment length (seconds)')
# parser.add_argument('--cv_maxlen', default=8, type=float,
#                     help='max audio length (seconds) in cv, to avoid OOM issue.')
# # Network architecture
# parser.add_argument('--N', default=64, type=int,
#                     help='Number of filters in autoencoder')
# parser.add_argument('--C', default=2, type=int, 
#                     help='Maximum number of speakers')
# parser.add_argument('--L', default=4, type=int, 
#                     help='Length of window in autoencoder') # L=2 in paper
# parser.add_argument('--H', default=4, type=int, 
#                     help='Number of head in Multi-head attention')
# parser.add_argument('--K', default=250, type=int, 
#                     help='segment size')
# parser.add_argument('--B', default=6, type=int, 
#                     help='Number of repeats')
# # Training config
# parser.add_argument('--use_cuda', type=int, default=1,
#                     help='Whether use GPU')
# parser.add_argument('--epochs', default=100, type=int,
#                     help='Number of maximum epochs')
# parser.add_argument('--half_lr', dest='half_lr', default=0, type=int,
#                     help='Halving learning rate when get small improvement')
# parser.add_argument('--early_stop', dest='early_stop', default=0, type=int,
#                     help='Early stop training when no improvement for 10 epochs')
# parser.add_argument('--max_norm', default=5, type=float,
#                     help='Gradient norm threshold to clip')
# # minibatch
# parser.add_argument('--shuffle', default=0, type=int,
#                     help='reshuffle the data at every epoch')
# parser.add_argument('--batch_size', default=3, type=int,
#                     help='Batch size')
# parser.add_argument('--num_workers', default=8, type=int,
#                     help='Number of workers to generate minibatch')
# # optimizer
# parser.add_argument('--optimizer', default='adam', type=str,
#                     choices=['sgd', 'adam'],
#                     help='Optimizer (support sgd and adam now)')
# parser.add_argument('--lr', default=0.125, type=float,
#                     help='Init learning rate')
# parser.add_argument('--momentum', default=0.0, type=float,
#                     help='Momentum for optimizer')
# parser.add_argument('--l2', default=0.0, type=float,
#                     help='weight decay (L2 penalty)')
# # save and load model
# parser.add_argument('--save_folder', default='exp/temp',
#                     help='Location to save epoch models')
# parser.add_argument('--checkpoint', dest='checkpoint', default=0, type=int,
#                     help='Enables checkpoint saving of model')
# parser.add_argument('--continue_from', default='',
#                     help='Continue from checkpoint model')
# parser.add_argument('--model_path', default='final.pth.tar',
#                     help='Location to save best validation model')
# # logging
# parser.add_argument('--print_freq', default=1000, type=int,
#                     help='Frequency of printing training infomation')
# parser.add_argument('--visdom', dest='visdom', type=int, default=0,
#                     help='Turn on visdom graphing')
# parser.add_argument('--visdom_epoch', dest='visdom_epoch', type=int, default=0,
#                     help='Turn on visdom graphing each epoch')
# parser.add_argument('--visdom_id', default='TasNet training',
#                     help='Identifier for visdom run')


# def main(args):
#     # Construct Solver
#     # data
#     tr_dataset = AudioDataset(args.train_dir, args.batch_size,
#                               sample_rate=args.sample_rate, segment=args.segment)
#     cv_dataset = AudioDataset(args.valid_dir, batch_size=1,  # 1 -> use less GPU memory to do cv
#                               sample_rate=args.sample_rate,
#                               segment=-1, cv_maxlen=args.cv_maxlen)  # -1 -> use full audio
#     tr_loader = AudioDataLoader(tr_dataset, batch_size=1,
#                                 shuffle=args.shuffle,
#                                 num_workers=args.num_workers)
#     cv_loader = AudioDataLoader(cv_dataset, batch_size=1,
#                                 num_workers=0)
#     data = {'tr_loader': tr_loader, 'cv_loader': cv_loader}
#     # model
#     model = DPTNet(args.N, args.C, args.L, args.H, args.K, args.B)
#     #print(model)
#     k = sum(p.numel() for p in model.parameters() if p.requires_grad)
#     print('# of parameters:', k)
    
#     if args.use_cuda:
#         os.environ["CUDA_VISIBLE_DEVICES"]='5,6,7'
#         model = torch.nn.DataParallel(model)
#         model.cuda()
#     # optimizer
#     if args.optimizer == 'sgd':
#         optimizier = torch.optim.SGD(model.parameters(),
#                                      lr=args.lr,
#                                      momentum=args.momentum,
#                                      weight_decay=args.l2)
#     elif args.optimizer == 'adam':
#         optimizier = torch.optim.Adam(model.parameters(),
#                                       lr=args.lr,
#                                       weight_decay=args.l2)
#     else:
#         print("Not support optimizer")
#         return

#     # solver
#     solver = Solver(data, model, optimizier, args)
#     solver.train()


# if __name__ == '__main__':
#     args = parser.parse_args()
#     print(args)
#     main(args)

import os
import argparse

import torch

from data import AudioDataLoader, AudioDataset
from solver import Solver
from dptnet_ms_conformer_eca import DPTNetMSConformerECA


parser = argparse.ArgumentParser(
    "Dual-path transformer with Multi-scale Conformer and ECA "
    "with Permutation Invariant Training"
)

# General config
parser.add_argument('--train_dir', type=str, default='data/tr',
                    help='directory including mix.json, s1.json and s2.json')
parser.add_argument('--valid_dir', type=str, default='data/cv',
                    help='directory including mix.json, s1.json and s2.json')
parser.add_argument('--sample_rate', default=8000, type=int,
                    help='Sample rate')
parser.add_argument('--segment', default=4, type=float,
                    help='Segment length (seconds)')
parser.add_argument('--cv_maxlen', default=8, type=float,
                    help='max audio length (seconds) in cv, to avoid OOM issue.')

# Network architecture
parser.add_argument('--N', default=64, type=int,
                    help='Number of filters in autoencoder')
parser.add_argument('--C', default=2, type=int,
                    help='Maximum number of speakers')
parser.add_argument('--L', default=4, type=int,
                    help='Length of window in autoencoder')
parser.add_argument('--H', default=4, type=int,
                    help='Number of heads in Multi-head attention')
parser.add_argument('--K', default=250, type=int,
                    help='segment size')
parser.add_argument('--B', default=6, type=int,
                    help='Number of repeats')

# New Conformer config
parser.add_argument('--ff_dim', default=256, type=int,
                    help='Feed-forward dimension in Conformer block')
parser.add_argument('--dropout', default=0.1, type=float,
                    help='Dropout rate in Conformer block')
parser.add_argument('--mask_nonlinear', default='relu', type=str,
                    choices=['relu', 'sigmoid', 'softmax'],
                    help='Non-linear function for mask estimation')

# Training config
parser.add_argument('--use_cuda', type=int, default=1,
                    help='Whether use GPU')
parser.add_argument('--gpu', default='0', type=str,
                    help='GPU id list, e.g. 0 or 0,1,2')
parser.add_argument('--epochs', default=100, type=int,
                    help='Number of maximum epochs')
parser.add_argument('--half_lr', dest='half_lr', default=0, type=int,
                    help='Halving learning rate when get small improvement')
parser.add_argument('--early_stop', dest='early_stop', default=0, type=int,
                    help='Early stop training when no improvement for 10 epochs')
parser.add_argument('--max_norm', default=5, type=float,
                    help='Gradient norm threshold to clip')

# minibatch
parser.add_argument('--shuffle', default=0, type=int,
                    help='reshuffle the data at every epoch')
parser.add_argument('--batch_size', default=2, type=int,
                    help='Batch size')
parser.add_argument('--num_workers', default=8, type=int,
                    help='Number of workers to generate minibatch')

# optimizer
parser.add_argument('--optimizer', default='adam', type=str,
                    choices=['sgd', 'adam'],
                    help='Optimizer')
parser.add_argument('--lr', default=1e-3, type=float,
                    help='Init learning rate')
parser.add_argument('--momentum', default=0.0, type=float,
                    help='Momentum for optimizer')
parser.add_argument('--l2', default=0.0, type=float,
                    help='weight decay')

# save and load model
parser.add_argument('--save_folder', default='exp/temp',
                    help='Location to save epoch models')
parser.add_argument('--checkpoint', dest='checkpoint', default=0, type=int,
                    help='Enables checkpoint saving of model')
parser.add_argument('--continue_from', default='',
                    help='Continue from checkpoint model')
parser.add_argument('--model_path', default='final.pth.tar',
                    help='Location to save best validation model')

# logging
parser.add_argument('--print_freq', default=1000, type=int,
                    help='Frequency of printing training information')
parser.add_argument('--visdom', dest='visdom', type=int, default=0,
                    help='Turn on visdom graphing')
parser.add_argument('--visdom_epoch', dest='visdom_epoch', type=int, default=0,
                    help='Turn on visdom graphing each epoch')
parser.add_argument('--visdom_id', default='TasNet training',
                    help='Identifier for visdom run')


def main(args):
    if args.use_cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    tr_dataset = AudioDataset(
        args.train_dir,
        args.batch_size,
        sample_rate=args.sample_rate,
        segment=args.segment
    )

    cv_dataset = AudioDataset(
        args.valid_dir,
        batch_size=1,
        sample_rate=args.sample_rate,
        segment=-1,
        cv_maxlen=args.cv_maxlen
    )

    tr_loader = AudioDataLoader(
        tr_dataset,
        batch_size=1,
        shuffle=args.shuffle,
        num_workers=args.num_workers
    )

    cv_loader = AudioDataLoader(
        cv_dataset,
        batch_size=1,
        num_workers=0
    )

    data = {
        'tr_loader': tr_loader,
        'cv_loader': cv_loader
    }

    model = DPTNetMSConformerECA(
        L=args.L,
        N=args.N,
        C=args.C,
        B=args.B,
        H=args.H,
        K=args.K,
        ff_dim=args.ff_dim,
        dropout=args.dropout,
        mask_nonlinear=args.mask_nonlinear
    )

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('# of parameters:', num_params)

    if args.use_cuda:
        model = torch.nn.DataParallel(model)
        model.cuda()

    if args.optimizer == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.l2
        )
    elif args.optimizer == 'adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.l2
        )
    else:
        print("Not support optimizer")
        return

    solver = Solver(data, model, optimizer, args)
    solver.train()


if __name__ == '__main__':
    args = parser.parse_args()
    print(args)
    main(args)