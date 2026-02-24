



def tensor_check(t):
    if not isinstance(t, list):
        return True

    if len(t) == 0:
        return False  

    first_is_list = isinstance(t[0], list)

    for item in t:
        if isinstance(item, list) != first_is_list:
            return False

    if first_is_list:
        child_len = len(t[0])
        for item in t:
            if len(item) != child_len:
                return False
            if not tensor_check(item):
                return False

    return True

 
def get_shape(t):
    if not isinstance(t, list):
        return ()

    if len(t) == 0:
        raise ValueError("Empty tensor")

    return (len(t),) + get_shape(t[0])



def numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n

def flatten(t):
    if not isinstance(t,list):
        return[t]
    out = []
    for item in t:
        out.extend(flatten(item))
    return out

def reshape(flat,shape):
    if shape == ():
        return flat[0]
    
    size = shape[0]
    rest = shape[1:]
    step = numel(rest)
    
    out = []
    idx = 0
    for _ in range(size):
        chunk = flat[idx:idx+step]
        out.append(reshape(chunk,rest))
        idx += step
    return out

def reshape_checked(flat, shape):
    if numel(shape) != len(flat):
        raise ValueError("Shape mismatch in reshape")
    return reshape(flat, shape)
    

class Tensor:
    def __init__(self,data):
        if not tensor_check(data):
            raise ValueError("Invaid Tensor")
        
        self.data = data
        self.shape = get_shape(data)
        self.ndim = len(self.shape)
        self.numel= numel(self.shape)
    
    def flatten(self):
        flat = flatten(self.data)
        return(Tensor(flat))
    
    def reshape(self, new_shape):
        flat = flatten(self.data)
        reshaped = reshape_checked(flat, new_shape)
        return Tensor(reshaped)

    def __repr__(self):
        return f"Tensor(shape={self.shape}, data={self.data})"
