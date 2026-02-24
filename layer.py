from tensor import Tensor


class Dense:
    def __init__(self, in_features, out_features):
        self.in_features = in_features
        self.out_features = out_features

        self.w = Tensor([
            [0.0 for _ in range(in_features)]
            for _ in range(out_features)
        ])
        self.b = Tensor([0.0 for _ in range(out_features)])

    def forward(self, x):
        if not isinstance(x, Tensor):
            raise TypeError("Input must be a Tensor")

        if x.ndim != 1:
            raise ValueError("Dense expects 1D input")

        if x.shape[0] != self.in_features:
            raise ValueError("Input size mismatch")

        self.x = x   

        out = []
        for i in range(self.out_features):
            s = 0.0
            for j in range(self.in_features):
                s += self.w.data[i][j] * x.data[j]
            s += self.b.data[i]
            out.append(s)

        return Tensor(out)

    def backward(self, grad_out, lr=0.1):
        """
        grad_out = dL/dz
        """

        dW = [[0.0]*self.in_features for _ in range(self.out_features)]
        db = [0.0]*self.out_features
        dx = [0.0]*self.in_features

        for i in range(self.out_features):
            db[i] = grad_out.data[i]
            for j in range(self.in_features):
                
                dW[i][j] = grad_out.data[i] * self.x.data[j]
                dx[j] += grad_out.data[i] * self.w.data[i][j]

                
                self.w.data[i][j] -= lr * dW[i][j]

            self.b.data[i] -= lr * db[i]

        return Tensor(dx)


class ReLU:
    def forward(self, x):
        if not isinstance(x, Tensor):
            raise TypeError("Input must be a Tensor")

        self.x = x   # cache input for backward

        out = []
        for v in x.data:
            out.append(v if v > 0 else 0.0)

        return Tensor(out)

    def backward(self, grad_out):
        grad = []
        for v, g in zip(self.x.data, grad_out.data):
            grad.append(g if v > 0 else 0.0)
        return Tensor(grad)
