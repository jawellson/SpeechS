# # Created on 2018/12
# # Author: Kaituo XU
# # Edited by yoonsanghyu

# import os
# import time
# import numpy as np
# import torch

# from pit_criterion import cal_loss

# class TransformerOptimizer(object):
#     """A simple wrapper class for learning rate scheduling"""

#     def __init__(self, optimizer, k, d_model, warmup_steps=4000):
#         self.optimizer = optimizer
#         self.k = k
#         self.init_lr = d_model ** (-0.5)
#         self.warmup_steps = warmup_steps
#         self.step_num = 0
#         self.epoch = 0
#         self.visdom_lr = None

#     def zero_grad(self):
#         self.optimizer.zero_grad()

#     def step(self, epoch):
#         self._update_lr(epoch)
#         # self._visdom()
#         self.optimizer.step()

#     def _update_lr(self, epoch):
#         self.step_num += 1
#         if self.step_num <= self.warmup_steps:
#             lr = self.k * self.init_lr * min(self.step_num ** (-0.5),
#                                              self.step_num * (self.warmup_steps ** (-1.5)))
#         else:
#             lr = 0.0004 * (0.98 ** ((epoch-1)//2))

#         for param_group in self.optimizer.param_groups:
#             param_group['lr'] = lr

#     def load_state_dict(self, state_dict):
#         self.optimizer.load_state_dict(state_dict)

#     def state_dict(self):
#         return self.optimizer.state_dict()

#     def set_k(self, k):
#         self.k = k

#     def set_visdom(self, visdom_lr, vis):
#         self.visdom_lr = visdom_lr  # Turn on/off visdom of learning rate
#         self.vis = vis  # visdom enviroment
#         self.vis_opts = dict(title='Learning Rate',
#                              ylabel='Leanring Rate', xlabel='step')
#         self.vis_window = None
#         self.x_axis = torch.LongTensor()
#         self.y_axis = torch.FloatTensor()

#     def _visdom(self):
#         if self.visdom_lr is not None:
#             self.x_axis = torch.cat(
#                 [self.x_axis, torch.LongTensor([self.step_num])])
#             self.y_axis = torch.cat(
#                 [self.y_axis, torch.FloatTensor([self.optimizer.param_groups[0]['lr']])])
#             if self.vis_window is None:
#                 self.vis_window = self.vis.line(X=self.x_axis, Y=self.y_axis,
#                                                 opts=self.vis_opts)
#             else:
#                 self.vis.line(X=self.x_axis, Y=self.y_axis, win=self.vis_window,
#                               update='replace')


# class Solver(object):
    
#     def __init__(self, data, model, optimizer, args):
#         self.tr_loader = data['tr_loader']
#         self.cv_loader = data['cv_loader']
#         self.model = model
#         self.optimizer =  TransformerOptimizer(optimizer, 0.2, 64)

#         # Training config
#         self.use_cuda = args.use_cuda
#         self.epochs = args.epochs
#         self.half_lr = args.half_lr
#         self.early_stop = args.early_stop
#         self.max_norm = args.max_norm
#         # save and load model
#         self.save_folder = args.save_folder
#         self.checkpoint = args.checkpoint
#         self.continue_from = args.continue_from
#         self.model_path = args.model_path
#         # logging
#         self.print_freq = args.print_freq
#         # visualizing loss using visdom
#         self.tr_loss = torch.Tensor(self.epochs)
#         self.cv_loss = torch.Tensor(self.epochs)
#         self.visdom = args.visdom
#         self.visdom_epoch = args.visdom_epoch
#         self.visdom_id = args.visdom_id
#         if self.visdom:
#             from visdom import Visdom
#             self.vis = Visdom(env=self.visdom_id)
#             self.vis_opts = dict(title=self.visdom_id,
#                                  ylabel='Loss', xlabel='Epoch',
#                                  legend=['train loss', 'cv loss'])
#             self.vis_window = None
#             self.vis_epochs = torch.arange(1, self.epochs + 1)

#         self._reset()

#     def _reset(self):
#         # Reset
#         if self.continue_from:
#             print('Loading checkpoint model %s' % self.continue_from)
#             cont = torch.load(self.continue_from)
#             self.start_epoch = cont['epoch']
#             self.model.load_state_dict(cont['model_state_dict'])
#             self.optimizer.load_state_dict(cont['optimizer_state'])
#             torch.set_rng_state(cont['trandom_state'])
#             np.random.set_state(cont['nrandom_state'])

#         else:
#             self.start_epoch = 0
#         # Create save folder
#         os.makedirs(self.save_folder, exist_ok=True)
#         self.prev_val_loss = float("inf")
#         self.best_val_loss = float("inf")
#         self.halving = False
#         self.val_no_impv = 0

#     def train(self):
#         # Train model multi-epoches
#         for epoch in range(self.start_epoch, self.epochs):
#             # Train one epoch
#             print("Training...")
#             self.model.train()  # Turn on BatchNorm & Dropout
#             start = time.time()
#             tr_avg_loss = self._run_one_epoch(epoch)
#             print('-' * 85)
#             print('Train Summary | End of Epoch {0} | Time {1:.2f}s | '
#                   'Train Loss {2:.3f}'.format(
#                       epoch + 1, time.time() - start, tr_avg_loss))
#             print('-' * 85)

#             # Save model each epoch
#             if self.checkpoint:
#                 file_path = os.path.join(
#                     self.save_folder, 'epoch%d.pth.tar' % (epoch + 1))
#                 torch.save({
#                     'epoch': epoch+1,
#                     'model_state_dict': self.model.state_dict(),
#                     'optimizer_state': self.optimizer.state_dict(),
#                     'trandom_state': torch.get_rng_state(),
#                     'nrandom_state': np.random.get_state()}, file_path)
#                 print('Saving checkpoint model to %s' % file_path)

#             # Cross validation
#             print('Cross validation...')
#             self.model.eval()  # Turn off Batchnorm & Dropout
#             with torch.no_grad():
#                 val_loss = self._run_one_epoch(epoch, cross_valid=True)
#             print('-' * 85)
#             print('Valid Summary | End of Epoch {0} | Time {1:.2f}s | '
#                   'Valid Loss {2:.3f}'.format(
#                       epoch + 1, time.time() - start, val_loss))
#             print('-' * 85)

#             # Adjust learning rate (halving)
#             if self.half_lr:
#                 if val_loss >= self.prev_val_loss:
#                     self.val_no_impv += 1
#                     if self.val_no_impv >= 3:
#                         self.halving = True
#                     if self.val_no_impv >= 10 and self.early_stop:
#                         print("No imporvement for 10 epochs, early stopping.")
#                         break
#                 else:
#                     self.val_no_impv = 0
#             if self.halving:
#                 optim_state = self.optimizer.state_dict()
#                 optim_state['param_groups'][0]['lr'] = \
#                     optim_state['param_groups'][0]['lr'] / 2.0
#                 self.optimizer.load_state_dict(optim_state)
#                 print('Learning rate adjusted to: {lr:.6f}'.format(
#                     lr=optim_state['param_groups'][0]['lr']))
#                 self.halving = False
#             self.prev_val_loss = val_loss

#             # Save the best model
#             self.tr_loss[epoch] = tr_avg_loss
#             self.cv_loss[epoch] = val_loss
#             if val_loss < self.best_val_loss:
#                 self.best_val_loss = val_loss
#                 best_file_path = os.path.join(
#                     self.save_folder, 'temp_best.pth.tar')
#                 torch.save({
#                     'epoch': epoch+1,
#                     'model_state_dict': self.model.state_dict(),
#                     'optimizer_state': self.optimizer.state_dict(),
#                     'trandom_state': torch.get_rng_state(),
#                     'nrandom_state': np.random.get_state()}, best_file_path)
#                 print("Find better validated model, saving to %s" % best_file_path)

#             # visualizing loss using visdom
#             if self.visdom:
#                 x_axis = self.vis_epochs[0:epoch + 1]
#                 y_axis = torch.stack(
#                     (self.tr_loss[0:epoch + 1], self.cv_loss[0:epoch + 1]), dim=1)
#                 if self.vis_window is None:
#                     self.vis_window = self.vis.line(
#                         X=x_axis,
#                         Y=y_axis,
#                         opts=self.vis_opts,
#                     )
#                 else:
#                     self.vis.line(
#                         X=x_axis.unsqueeze(0).expand(y_axis.size(
#                             1), x_axis.size(0)).transpose(0, 1),  # Visdom fix
#                         Y=y_axis,
#                         win=self.vis_window,
#                         update='replace',
#                     )

#     def _run_one_epoch(self, epoch, cross_valid=False):
#         start = time.time()
#         total_loss = 0

#         data_loader = self.tr_loader if not cross_valid else self.cv_loader

#         # visualizing loss using visdom
#         if self.visdom_epoch and not cross_valid:
#             vis_opts_epoch = dict(title=self.visdom_id + " epoch " + str(epoch),
#                                   ylabel='Loss', xlabel='Epoch')
#             vis_window_epoch = None
#             vis_iters = torch.arange(1, len(data_loader) + 1)
#             vis_iters_loss = torch.Tensor(len(data_loader))

#         for i, (data) in enumerate(data_loader):
#             padded_mixture, mixture_lengths, padded_source = data
#             if self.use_cuda:
#                 padded_mixture = padded_mixture.cuda()
#                 mixture_lengths = mixture_lengths.cuda()
#                 padded_source = padded_source.cuda()
#             estimate_source = self.model(padded_mixture)
#             loss, max_snr, estimate_source, reorder_estimate_source = \
#                 cal_loss(padded_source, estimate_source, mixture_lengths)
#             if not cross_valid:
#                 self.optimizer.zero_grad()
#                 loss.backward()
#                 torch.nn.utils.clip_grad_norm_(self.model.parameters(),
#                                                self.max_norm)
#                 self.optimizer.step(epoch)

#             total_loss += loss.item()

#             if i % self.print_freq == 0:
#                 print('Epoch {0} | Iter {1} | Average Loss {2:.3f} | '
#                       'Current Loss {3:.6f} | {4:.1f} ms/batch'.format(
#                           epoch + 1, i + 1, total_loss / (i + 1),
#                           loss.item(), 1000 * (time.time() - start) / (i + 1)),
#                       flush=True)

#             # visualizing loss using visdom
#             if self.visdom_epoch and not cross_valid:
#                 vis_iters_loss[i] = loss.item()
#                 if i % self.print_freq == 0:
#                     x_axis = vis_iters[:i+1]
#                     y_axis = vis_iters_loss[:i+1]
#                     if vis_window_epoch is None:
#                         vis_window_epoch = self.vis.line(X=x_axis, Y=y_axis,
#                                                          opts=vis_opts_epoch)
#                     else:
#                         self.vis.line(X=x_axis, Y=y_axis, win=vis_window_epoch,
#                                       update='replace')

#         return total_loss / (i + 1)
# Created on 2018/12
# Author: Kaituo XU
# Edited by yoonsanghyu
# Modified for DPTNetMSConformerECA

import os
import time
import numpy as np
import torch

from pit_criterion import cal_loss


class TransformerOptimizer(object):
    """
    Optional Transformer-style learning rate scheduler.

    注意：
    如果使用这个 wrapper，会覆盖 argparse 中 optimizer 的初始 lr。
    对于改进后的 Multi-scale Conformer + ECA 模型，默认不建议启用。
    """

    def __init__(self, optimizer, k, d_model, warmup_steps=4000):
        self.optimizer = optimizer
        self.k = k
        self.init_lr = d_model ** (-0.5)
        self.warmup_steps = warmup_steps
        self.step_num = 0
        self.epoch = 0
        self.visdom_lr = None

    def zero_grad(self):
        self.optimizer.zero_grad()

    def step(self, epoch):
        self._update_lr(epoch)
        self.optimizer.step()

    def _update_lr(self, epoch):
        self.step_num += 1

        if self.step_num <= self.warmup_steps:
            lr = self.k * self.init_lr * min(
                self.step_num ** (-0.5),
                self.step_num * (self.warmup_steps ** (-1.5))
            )
        else:
            lr = 0.0004 * (0.98 ** ((epoch - 1) // 2))

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict)

    def state_dict(self):
        return self.optimizer.state_dict()

    def set_k(self, k):
        self.k = k


class Solver(object):

    def __init__(self, data, model, optimizer, args):
        self.tr_loader = data['tr_loader']
        self.cv_loader = data['cv_loader']
        self.model = model

        # =====================================================
        # Optimizer
        # =====================================================
        # 默认使用 train.py 中创建的 optimizer，例如 Adam(lr=1e-3)。
        # 不再默认套 TransformerOptimizer，否则会覆盖 args.lr。
        self.use_transformer_scheduler = getattr(args, "use_transformer_scheduler", 0)

        if self.use_transformer_scheduler:
            d_model = getattr(args, "N", 64)
            warmup_steps = getattr(args, "warmup_steps", 4000)
            self.optimizer = TransformerOptimizer(
                optimizer,
                k=0.2,
                d_model=d_model,
                warmup_steps=warmup_steps
            )
            print("Using TransformerOptimizer scheduler.")
        else:
            self.optimizer = optimizer
            print("Using standard optimizer lr:",
                  self.optimizer.param_groups[0]['lr'])

        # =====================================================
        # Training config
        # =====================================================
        self.use_cuda = args.use_cuda
        self.epochs = args.epochs
        self.half_lr = args.half_lr
        self.early_stop = args.early_stop
        self.max_norm = args.max_norm

        # =====================================================
        # Save and load model
        # =====================================================
        self.save_folder = args.save_folder
        self.checkpoint = args.checkpoint
        self.continue_from = args.continue_from
        self.model_path = args.model_path

        # =====================================================
        # Logging
        # =====================================================
        self.print_freq = args.print_freq

        self.tr_loss = torch.Tensor(self.epochs)
        self.cv_loss = torch.Tensor(self.epochs)

        self.visdom = args.visdom
        self.visdom_epoch = args.visdom_epoch
        self.visdom_id = args.visdom_id

        if self.visdom:
            from visdom import Visdom
            self.vis = Visdom(env=self.visdom_id)
            self.vis_opts = dict(
                title=self.visdom_id,
                ylabel='Loss',
                xlabel='Epoch',
                legend=['train loss', 'cv loss']
            )
            self.vis_window = None
            self.vis_epochs = torch.arange(1, self.epochs + 1)

        self._reset()

    # =========================================================
    # Checkpoint helpers
    # =========================================================

    def _get_model_state_dict(self):
        """
        DataParallel 兼容保存。
        """
        if isinstance(self.model, torch.nn.DataParallel):
            return self.model.module.state_dict()
        return self.model.state_dict()

    def _load_model_state_dict(self, state_dict):
        """
        自动兼容 DataParallel / 非 DataParallel checkpoint。
        """
        model_state = self.model.state_dict()

        checkpoint_has_module = list(state_dict.keys())[0].startswith("module.")
        model_has_module = list(model_state.keys())[0].startswith("module.")

        if checkpoint_has_module and not model_has_module:
            new_state_dict = {}
            for k, v in state_dict.items():
                new_state_dict[k.replace("module.", "", 1)] = v
            state_dict = new_state_dict

        elif not checkpoint_has_module and model_has_module:
            new_state_dict = {}
            for k, v in state_dict.items():
                new_state_dict["module." + k] = v
            state_dict = new_state_dict

        self.model.load_state_dict(state_dict, strict=True)

    def _save_checkpoint(self, file_path, epoch):
        torch.save({
            'epoch': epoch,
            'model_state_dict': self._get_model_state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'trandom_state': torch.get_rng_state(),
            'nrandom_state': np.random.get_state()
        }, file_path)

    def _reset(self):
        if self.continue_from:
            print('Loading checkpoint model %s' % self.continue_from)

            if self.use_cuda:
                cont = torch.load(self.continue_from)
            else:
                cont = torch.load(self.continue_from, map_location='cpu')

            self.start_epoch = cont['epoch']

            self._load_model_state_dict(cont['model_state_dict'])
            self.optimizer.load_state_dict(cont['optimizer_state'])

            if 'trandom_state' in cont:
                torch.set_rng_state(cont['trandom_state'])

            if 'nrandom_state' in cont:
                np.random.set_state(cont['nrandom_state'])

            print("Resume training from epoch %d" % self.start_epoch)

        else:
            self.start_epoch = 0

        os.makedirs(self.save_folder, exist_ok=True)

        self.prev_val_loss = float("inf")
        self.best_val_loss = float("inf")
        self.halving = False
        self.val_no_impv = 0

    # =========================================================
    # Train
    # =========================================================

    def train(self):
        for epoch in range(self.start_epoch, self.epochs):
            print("Training...")
            self.model.train()

            start = time.time()
            tr_avg_loss = self._run_one_epoch(epoch, cross_valid=False)

            print('-' * 85)
            print('Train Summary | End of Epoch {0} | Time {1:.2f}s | '
                  'Train Loss {2:.3f}'.format(
                      epoch + 1,
                      time.time() - start,
                      tr_avg_loss))
            print('-' * 85)

            if self.checkpoint:
                file_path = os.path.join(
                    self.save_folder,
                    'epoch%d.pth.tar' % (epoch + 1)
                )
                self._save_checkpoint(file_path, epoch + 1)
                print('Saving checkpoint model to %s' % file_path)

            print('Cross validation...')
            self.model.eval()

            with torch.no_grad():
                val_loss = self._run_one_epoch(epoch, cross_valid=True)

            print('-' * 85)
            print('Valid Summary | End of Epoch {0} | Time {1:.2f}s | '
                  'Valid Loss {2:.3f}'.format(
                      epoch + 1,
                      time.time() - start,
                      val_loss))
            print('-' * 85)

            # =================================================
            # Half learning rate / Early stop
            # =================================================
            if self.half_lr:
                if val_loss >= self.prev_val_loss:
                    self.val_no_impv += 1

                    if self.val_no_impv >= 3:
                        self.halving = True

                    if self.val_no_impv >= 10 and self.early_stop:
                        print("No improvement for 10 epochs, early stopping.")
                        break
                else:
                    self.val_no_impv = 0

            if self.halving:
                if isinstance(self.optimizer, TransformerOptimizer):
                    optim_state = self.optimizer.state_dict()
                else:
                    optim_state = self.optimizer.state_dict()

                for param_group in optim_state['param_groups']:
                    param_group['lr'] = param_group['lr'] / 2.0

                self.optimizer.load_state_dict(optim_state)

                current_lr = optim_state['param_groups'][0]['lr']
                print('Learning rate adjusted to: {lr:.6f}'.format(
                    lr=current_lr))

                self.halving = False

            self.prev_val_loss = val_loss

            # =================================================
            # Save best model
            # =================================================
            self.tr_loss[epoch] = tr_avg_loss
            self.cv_loss[epoch] = val_loss

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss

                best_file_path = os.path.join(
                    self.save_folder,
                    'temp_best.pth.tar'
                )

                self._save_checkpoint(best_file_path, epoch + 1)

                print("Find better validated model, saving to %s" %
                      best_file_path)

            # =================================================
            # Visdom
            # =================================================
            if self.visdom:
                x_axis = self.vis_epochs[0:epoch + 1]
                y_axis = torch.stack(
                    (
                        self.tr_loss[0:epoch + 1],
                        self.cv_loss[0:epoch + 1]
                    ),
                    dim=1
                )

                if self.vis_window is None:
                    self.vis_window = self.vis.line(
                        X=x_axis,
                        Y=y_axis,
                        opts=self.vis_opts,
                    )
                else:
                    self.vis.line(
                        X=x_axis.unsqueeze(0).expand(
                            y_axis.size(1),
                            x_axis.size(0)
                        ).transpose(0, 1),
                        Y=y_axis,
                        win=self.vis_window,
                        update='replace',
                    )

    # =========================================================
    # One epoch
    # =========================================================

    def _run_one_epoch(self, epoch, cross_valid=False):
        start = time.time()
        total_loss = 0.0

        data_loader = self.tr_loader if not cross_valid else self.cv_loader

        if self.visdom_epoch and not cross_valid:
            vis_opts_epoch = dict(
                title=self.visdom_id + " epoch " + str(epoch),
                ylabel='Loss',
                xlabel='Iteration'
            )
            vis_window_epoch = None
            vis_iters = torch.arange(1, len(data_loader) + 1)
            vis_iters_loss = torch.Tensor(len(data_loader))

        for i, data in enumerate(data_loader):
            padded_mixture, mixture_lengths, padded_source = data

            if self.use_cuda:
                padded_mixture = padded_mixture.cuda(non_blocking=True)
                mixture_lengths = mixture_lengths.cuda(non_blocking=True)
                padded_source = padded_source.cuda(non_blocking=True)

            # =================================================
            # Forward
            # 新模型输出: [B, C, T]
            # 原 cal_loss 可继续使用。
            # =================================================
            estimate_source = self.model(padded_mixture)

            loss, max_snr, estimate_source, reorder_estimate_source = cal_loss(
                padded_source,
                estimate_source,
                mixture_lengths
            )

            # 防止异常 loss 继续反传
            if torch.isnan(loss) or torch.isinf(loss):
                print("Warning: NaN or Inf loss detected at "
                      "Epoch {} Iter {}. Skip this batch.".format(
                          epoch + 1,
                          i + 1
                      ))
                continue

            if not cross_valid:
                self.optimizer.zero_grad()

                loss.backward()

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.max_norm
                )

                if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                    print("Warning: NaN or Inf grad norm detected at "
                          "Epoch {} Iter {}. Skip optimizer step.".format(
                              epoch + 1,
                              i + 1
                          ))
                    self.optimizer.zero_grad()
                    continue

                if isinstance(self.optimizer, TransformerOptimizer):
                    self.optimizer.step(epoch)
                else:
                    self.optimizer.step()

            total_loss += loss.item()

            if i % self.print_freq == 0:
                if isinstance(self.optimizer, TransformerOptimizer):
                    current_lr = self.optimizer.optimizer.param_groups[0]['lr']
                else:
                    current_lr = self.optimizer.param_groups[0]['lr']

                print('Epoch {0} | Iter {1} | Average Loss {2:.3f} | '
                      'Current Loss {3:.6f} | LR {4:.6e} | '
                      '{5:.1f} ms/batch'.format(
                          epoch + 1,
                          i + 1,
                          total_loss / (i + 1),
                          loss.item(),
                          current_lr,
                          1000 * (time.time() - start) / (i + 1)
                      ),
                      flush=True)

            if self.visdom_epoch and not cross_valid:
                vis_iters_loss[i] = loss.item()

                if i % self.print_freq == 0:
                    x_axis = vis_iters[:i + 1]
                    y_axis = vis_iters_loss[:i + 1]

                    if vis_window_epoch is None:
                        vis_window_epoch = self.vis.line(
                            X=x_axis,
                            Y=y_axis,
                            opts=vis_opts_epoch
                        )
                    else:
                        self.vis.line(
                            X=x_axis,
                            Y=y_axis,
                            win=vis_window_epoch,
                            update='replace'
                        )

        return total_loss / (i + 1)