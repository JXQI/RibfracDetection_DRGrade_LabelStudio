from torch import optim

class Optimizer:
    def __init__(self, model_parameters, lr=0.01, momentum=0.9, weight_decay=0.0001):
        self.model_parameters = model_parameters
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
    def sgd(self):
        return optim.SGD(self.model_parameters, lr=self.lr, momentum=self.momentum)
    def adam(self):
        return optim.Adam(self.model_parameters, lr=self.lr)
    def adamw(self):
        optimizer = optim.AdamW(self.model_parameters, lr=self.lr)
        return optimizer