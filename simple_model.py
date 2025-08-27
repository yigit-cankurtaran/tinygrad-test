from tinygrad import tensor, nn
from tinygrad.nn.datasets import mnist

class Model:
    def __init__(self):
        self.l1 = nn.Conv2d(1,32,kernel_size=(3,3))
        self.l2 = nn.Conv2d(32,64,kernel_size=(3,3))
        self.l3 = nn.Linear(1600, 10)

    def __call__(self, x:tensor) -> tensor:
        x = self.l1(x).relu.max_pool2d((2,2))
        x = self.l2(x).relu.max_pool2d((2,2))
        return self.l(x.flatten(1).dropout(0.5))

X_train, Y_train, X_test, Y_test = mnist()
print(X_train.shape, Y_train.shape, X_test.shape, Y_test.shape)
