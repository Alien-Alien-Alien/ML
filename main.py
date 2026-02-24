from tensor import Tensor
from layer import Dense, ReLU
from loss import MSE


dense1 = Dense(4, 5)
relu1 = ReLU()

dense2 = Dense(5, 3)
relu2 = ReLU()

dense3 = Dense(3, 2)

loss_fn = MSE()


X = [
    Tensor([1.0, 2.0, 3.0, 4.0]),
    Tensor([0.0, 1.0, 0.0, 3.0]),
]

Y = [
    Tensor([1.0, 0.0]),
    Tensor([0.0, 1.0]),
]

lr = 0.1

for epoch in range(100):
    total_loss = 0.0

    for x, y_true in zip(X, Y):
       
        z1 = dense1.forward(x)
        a1 = relu1.forward(z1)

        z2 = dense2.forward(a1)
        a2 = relu2.forward(z2)

        z3 = dense3.forward(a2)

        loss = loss_fn.forward(z3, y_true)
        total_loss += loss.data

    
        grad = loss_fn.backward()       
        grad = dense3.backward(grad, lr)

        grad = relu2.backward(grad)
        grad = dense2.backward(grad, lr)

        grad = relu1.backward(grad)
        grad = dense1.backward(grad, lr)

    print(f"Epoch {epoch}, avg loss = {total_loss / len(X)}")
