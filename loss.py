from tensor import Tensor

class MSE:
    def forward(self, y_pred, y_true):
        if not isinstance(y_pred, Tensor) or not isinstance(y_true, Tensor):
            raise TypeError("Inputs must be Tensors")

        if y_pred.shape != y_true.shape:
            raise ValueError("Shape mismatch in MSE")

      
        self.y_pred = y_pred
        self.y_true = y_true

        n = y_pred.numel
        s = 0.0

        for yp, yt in zip(y_pred.data, y_true.data):
            diff = yp - yt
            s += diff * diff

        return Tensor(s / n)

    def backward(self):
        n = self.y_pred.numel
        grad = []

        for yp, yt in zip(self.y_pred.data, self.y_true.data):
            grad.append(2 * (yp - yt) / n)

        return Tensor(grad)
