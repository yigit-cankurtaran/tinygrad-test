from tinygrad import nn
from tinygrad.tensor import Tensor
from tinygrad.nn.datasets import mnist
from tinygrad.engine.jit import TinyJit
import timeit

class Model:
    def __init__(self):
        self.l1 = nn.Conv2d(1,32,kernel_size=(3,3))
        self.l2 = nn.Conv2d(32,64,kernel_size=(3,3))
        self.l3 = nn.Linear(1600, 10)

    def __call__(self, x:Tensor) -> Tensor:
        x = self.l1(x).relu().max_pool2d((2,2))
        x = self.l2(x).relu().max_pool2d((2,2))
        return self.l3(x.flatten(1).dropout(0.5))

# using mnist, included in tinygrad
X_train, Y_train, X_test, Y_test = mnist()
print(X_train.shape, Y_train.shape, X_test.shape, Y_test.shape)

# creating and using model
model = Model()
acc = (model(X_test).argmax(axis=1) == Y_test).mean()
print(acc.item())

# we will use adam
optim = nn.optim.Adam(nn.state.get_parameters(model))
batch_size = 128
def step():
    Tensor.training = True #for dropout to work
    samples = Tensor.randint(batch_size, high=X_train.shape[0])
    X, Y = X_train[samples], Y_train[samples]
    optim.zero_grad()
    loss = model(X).sparse_categorical_crossentropy(Y).backward()
    optim.step()
    return loss

jit_step = TinyJit(step)

epochs = 7000
for step in range(7000):
    loss = jit_step()

    if step % 100 == 0:
        Tensor.training = False
        acc = (model(X_test).argmax(axis=1) == Y_test).mean().item()
        print(f"step {step:4d}, loss {loss.item():.2f}, acc {acc*100.:.2f}%")
        
