


class AbstractMIA:
    
    def __init__(self):
        pass
    
    def fit(self, dataset): #TODO is this the right signature ???
        raise NotImplementedError
    
    def predict(self, dataset):
        raise NotImplementedError
    
    