from typing import Any

class WrappedTargetModel:
    
    def __init__(self, model: Any):
        self.model = model
        self.shadow_trainer = None
        
