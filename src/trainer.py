from abc import ABC, abstractmethod
from typing import Optional, List, Type, Tuple, Dict

import torch
from tqdm.auto import tqdm
from src.core import ConditionalProbabilityPath

import math


class Trainer(ABC):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    @abstractmethod
    def get_train_loss(self, **kwargs) -> torch.Tensor:
        pass

    def get_optimizer(self, lr: float):
        return torch.optim.Adam(self.model.parameters(), lr=lr)

    # Añadimos callback y callback_every
    def train(self, num_steps: int, device: torch.device, lr: float = 1e-3, 
              callback=None, callback_every: int = 1000,  name="name", **kwargs) -> List[float]:
        # Report model size
        size_b = model_size_b(self.model) if 'model_size_b' in globals() else 0
        print(f'Training model with size: {size_b / (1024**2):.3f} MiB')
        
        # Start
        self.model.to(device)
        opt = self.get_optimizer(lr)
        self.model.train()
        
        # Inicializamos la lista para guardar el historial
        history = []

        # Train loop
        pbar = tqdm(range(num_steps))
        for step in pbar:
            opt.zero_grad()
            loss = self.get_train_loss(**kwargs)
            loss.backward()
            opt.step()
            
            # Guardamos el valor en el historial
            loss_val = loss.item()
            history.append(loss_val)
            pbar.set_description(f'Step {step}, loss: {loss_val:.3f}')
            
            # --- EL CALLBACK ---
            if callback is not None and step > 0 and step % callback_every == 0:
                self.model.eval() # Congela el modelo (BatchNorm, etc)
                with torch.no_grad(): # Apaga el cálculo de gradientes
                    callback(self.model, step)
                self.model.train() # Vuelve a modo entrenamiento

        # Finish
        self.model.eval()
        # Guardado automático de seguridad al terminar
        torch.save(self.model.state_dict(), f"{name}.pth")
        
        return history

class ConditionalFlowMatchingTrainer(Trainer):
    def __init__(self, path: ConditionalProbabilityPath, model: MLPVectorField, **kwargs):
        super().__init__(model, **kwargs)
        self.path = path

    def get_train_loss(self, batch_size: int) -> torch.Tensor:
        z = self.path.p_data.sample(batch_size) # (bs, dim)
        t = torch.rand(batch_size,1).to(z) # (bs, 1)
        x = self.path.sample_conditional_path(z,t) # (bs, dim)

        ut_theta = self.model(x,t) # (bs, dim)
        ut_ref = self.path.conditional_vector_field(x,z,t) # (bs, dim)
        error = torch.sum(torch.square(ut_theta - ut_ref), dim=-1) # (bs,)
        return torch.mean(error)

        
class ConditionalScoreMatchingTrainer(Trainer):
    def __init__(self, path: ConditionalProbabilityPath, model: MLPScore, **kwargs):
        super().__init__(model, **kwargs)
        self.path = path

    def get_train_loss(self, batch_size: int) -> torch.Tensor:
        z = self.path.p_data.sample(batch_size) # (bs, dim)
        t = torch.rand(batch_size,1).to(z) # (bs, 1)
        x = self.path.sample_conditional_path(z,t) # (bs, dim)

        s_theta = self.model(x,t) # (bs, dim)
        s_ref = self.path.conditional_score(x,z,t) # (bs, dim)
        mse = torch.sum(torch.square(s_theta - s_ref), dim=-1) # (bs,)
        return torch.mean(mse)


class ImageFlowMatchingTrainer(ConditionalFlowMatchingTrainer):
    def get_train_loss(self, batch_size: int) -> torch.Tensor:
        z = self.path.p_data.sample(batch_size).float()
        
        t = torch.rand(batch_size, 1, 1, 1).to(z) 
        
        x = self.path.sample_conditional_path(z, t) 
        ut_theta = self.model(x, t) 
        ut_ref = self.path.conditional_vector_field(x, z, t) 
        
        error = torch.sum(torch.square(ut_theta - ut_ref).view(batch_size, -1), dim=-1)
        return torch.mean(error)

class ImageScoreMatchingTrainer(ConditionalScoreMatchingTrainer):
    def get_train_loss(self, batch_size: int) -> torch.Tensor:

        z = self.path.p_data.sample(batch_size).float()
        
        t = (torch.rand(batch_size, 1, 1, 1) * 0.99).to(z) 
        
        x = self.path.sample_conditional_path(z, t) 
        s_theta = self.model(x, t) 
        s_ref = self.path.conditional_score(x, z, t) 
        
        # Calculamos el MSE base (aplanando las imágenes)
        mse = torch.sum(torch.square(s_theta - s_ref).view(batch_size, -1), dim=-1) # (bs,)
        
        # SOLUCIÓN 2: Ponderación de Likelihood (Loss Weighting)
        # Multiplicamos el error por beta(t)^2 para estabilizar los gradientes
        beta_t = self.path.beta(t).view(batch_size)
        loss_weight = beta_t ** 2
        
        weighted_mse = mse * loss_weight
        
        return torch.mean(weighted_mse)