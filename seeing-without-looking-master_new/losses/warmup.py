# @Time     :2021/11/27 下午3:52
# @Author   : jinxiaoqiang
# @Email    :18811610296@163.com
from torch.optim.lr_scheduler import _LRScheduler

class WarmUpLR(_LRScheduler):
    def __init__(self, optimer, total_iters, last_epoch=-1):
        """
        指定epoch内逐渐增大学习率,需要指定epoch的范围
        Args:
            optimer:
            total_iters:
            last_epoch:
        """
        self.total_iters = total_iters

        super().__init__(optimer, last_epoch)
    def get_lr(self):
        return [base_lr*self.last_epoch/(self.total_iters+1e-8) for base_lr in self.base_lrs]

if __name__=="__main__":
    import torch
    from matplotlib import pyplot as plt
    from vit_pytorch import ViT

    # Train loop
    model = ViT(
        image_size=10,
        patch_size=1,
        num_classes=6,
        dim=1024,
        depth=2,  # 6
        heads=1,  # 16
        mlp_dim=2048,
        dropout=0.1,
        emb_dropout=0.1,
        channels=256
    )

    optimer = torch.optim.AdamW(model.parameters(), lr=0.0001, betas=(0.9, 0.999), weight_decay=0.01)
    # lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimer, milestones=[100//3],gamma=0.1)
    warmup_epoch = 10
    warmup_sheduler = WarmUpLR(optimer, 14 * warmup_epoch)
    lr = []
    for epoch in range(100):
        for batch in range(14):
            optimer.zero_grad()
            optimer.step()
            # print(optimer.param_groups[0]["lr"])
            if epoch < warmup_epoch:
                warmup_sheduler.step()
        lr.append(optimer.param_groups[0]["lr"])

    plt.plot(range(len(lr)), lr)
    plt.show()
