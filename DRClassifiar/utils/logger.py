import copy
import shutil
import time
import os
import json
import torch

class Logger(object):
    def __init__(self, cfg_file, params, print_=True, dataset='cascade101'):
        self.folder = "logs/" + os.path.basename(cfg_file).split('.')[0]
        if not os.path.exists(self.folder):
            os.makedirs(self.folder)
        shutil.copy(cfg_file, self.folder)  # copy config file
        self.params = params
        print("\n               NEW MODEL\n", self.folder)

        self.train_losses = []
        self.train_accuracies = []
        self.train_kappa = []
        self.train_f1score = []
        self.val_losses = []
        self.val_accuracies = []
        self.val_kappa = []
        self.val_f1score = []

        self.aps = []
        self.learning_rates = []
        self.n_epoch = 0
        self.best = None
        self.best_epoch = None
        self.best_model = None
        self.start = time.time()
        self.dataset = dataset
        self._init_is_better()

        # per class acc ///add by jinxiaoqiang
        self.per_class_trains = []
        self.per_class_vals = []
        self.last_model = None

    def epoch(self, model, optimizer, epoch, loss, acc, kappa, f1score, per_class_train, val_loss, val_acc, val_kappa, val_f1score, per_class_val, lr):
        loss = float(loss) # tensor--> float
        val_loss = float(val_loss)
        is_best = False
        self.n_epoch = epoch
        if self.best is None:
            self.best = val_acc
            self.best_epoch = self.n_epoch
            self.best_model = copy.deepcopy(model.state_dict())
            is_best = True

        if self.is_better(val_acc, self.best):
            self.best = val_acc
            self.best_epoch = self.n_epoch
            self.best_model = copy.deepcopy(model.state_dict())
            is_best = True
        # save states to resume
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch
        }
        torch.save(checkpoint, self.folder + "/resume.pt".format(epoch))

        self._print_progress(loss, acc, kappa, f1score, per_class_train, val_loss, val_acc, val_kappa, val_f1score, per_class_val, is_best=is_best)
        # per_class
        self.per_class_trains.append(per_class_train)
        self.per_class_vals.append(per_class_val)

        self.train_losses.append(loss)
        self.train_accuracies.append(acc)
        self.train_kappa.append(kappa)
        self.train_f1score.append(f1score)
        self.val_losses.append(val_loss)
        self.val_accuracies.append(val_acc)
        self.val_kappa.append(val_kappa)
        self.val_f1score.append(val_f1score)
        self.learning_rates.append(lr)
        self.num_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

        self.last_model = copy.deepcopy(model.state_dict())  # add by jinxiaoqiang

    def close(self):
        # self.writer.close()
        print(" -> Best:", round(self.best, 4), ". Best epoch:", self.best_epoch)
        stats = {
            "best": self.best,
            "best_epoch": self.best_epoch,
            "dataset": self.dataset,
            "ap": self.aps,
            "train_loss": self.train_losses,
            "train_accuracy": self.train_accuracies,
            "train_kappa": self.train_kappa,
            "train_f1score": self.train_f1score,
            "per_class_train": self.per_class_trains,  # by jinxiaoqiang
            "val_loss": self.val_losses,
            "val_accuracy": self.val_accuracies,
            "val_kappa": self.val_kappa,
            "val_f1score": self.val_f1score,
            "per_class_val": self.per_class_vals,  # by jinxiaoqiang
            "num_parameters": self.num_parameters,
            "learning_rate": self.learning_rates,
            "epochs": self.n_epoch,
            "time": time.time() - self.start,
        }

        if not os.path.exists(self.folder):
            os.makedirs(self.folder)
        with open(self.folder + "/training_logs.json", "w") as json_file:
            json.dump(stats, json_file)
        # with open(self.folder + "/params.json", "w") as json_file:
        #     json.dump(self.params, json_file)
        torch.save(self.best_model, self.folder + "/best_model.pt")
        torch.save(self.last_model, self.folder + "/last_model.pt")

    def printBold(self, text):
        print("\033[1m" + str(text) + "\033[0m")

    def _print_progress(self, loss, acc, kappa, f1score, per_class_train, val_loss, val_acc, val_kappa, val_f1score, per_class_val, is_best=False):
        if is_best:
            print_fn = self.printBold
        else:
            print_fn = print

        print_fn(
            "---------- epoch %d completed ---------- t=%.1fm"
            % (self.n_epoch, (time.time() - self.start) / 60)
        )
        # print_fn("Training set: Loss: %.4f  Acc: %.2f %%  PerClass_Acc: %.2f" % (loss, acc, per_class_train))
        # print_fn("Validation  : Loss: %.4f  Acc: %.2f %%  PerClass_Acc: %.2f" % (val_loss, val_acc, per_class_val))
        print("Training set: Loss: {:.2f}  roc_auc: {:.2f}  Kappa: {:.2f}  f1score: {:.2f}  PerClass_Acc: {}".format(loss, acc, kappa, f1score, per_class_train))
        print("Validation  : Loss: {:.2f}  roc_auc: {:.2f}  Kappa: {:.2f}  f1score: {:.2f}  PerClass_Acc: {}".format(val_loss, val_acc, val_kappa, val_f1score, per_class_val))

    def _init_is_better(self, mode="ap"):
        if mode not in {"loss", "acc", "ap"}:
            raise ValueError("mode " + mode + " is unknown!")
        if mode == "loss":
            self.is_better = lambda a, best: a < best
        else:
            self.is_better = lambda a, best: a > best


class EarlyStopping(object):
    def __init__(self, mode="max", patience=5, delta=0.0001):
        self.best = None
        self.counter = 0
        self.patience = patience
        self.mode = mode
        self.delta = delta
        self.is_better = None
        self._init_is_better(mode)

    def _init_is_better(self, mode):
        if mode == "min":
            self.is_better = lambda a, best: a <= best - self.delta
        else:
            self.is_better = lambda a, best: a >= best + self.delta

    def step(self, ap):
        if self.best is None:
            self.best = ap
            return False

        if self.is_better(ap, self.best):
            self.counter = 0
            self.best = ap
        else:
            self.counter += 1

        if self.counter >= self.patience:
            return True

        return False


class LrScheduler(object):
    def __init__(self, optimizer, return_to_max=True):
        self.params = {
            "mode": "min",  # 指标不再变化的时候,改变学习率
            "factor": 0.6,  # 学习率调整的倍数,lr = lr * factor
            "patience": 10,  # 不变的周期
            "cooldown": 10,  # 冷却时间,调整学习率之后让模型再训练一段时间在重启检测模式
            "threshold": 0.0001,  # 控制当前指标和best指标之间的差异
            "threshold_mode": "abs",  # 判断指标是否达到最优的模式
            "verbose": True,  # 是否每一次都输出学习率
        }
        self.return_to_max = return_to_max
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, **self.params
        )
        self.lr = self.get_lr()

    def get_lr(self):
        return self.scheduler.optimizer.param_groups[0]["lr"]

    def step(self, metrics):
        self.scheduler.step(metrics)

        ###############changed by jinxiaoqiang#################
        # if self.get_lr() < self.lr:
        #     self.lr = self.get_lr()
        #     return True
        # return False
