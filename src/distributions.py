from abc import ABC, abstractmethod
from typing import Optional, List, Type, Tuple, Dict

import numpy as np
import torch
import torch.distributions as D
import torch.nn as nn

from sklearn.datasets import make_moons

from torchvision.datasets import MNIST
from torchvision.transforms import transforms


class Sampleable(ABC):
    """
    Distribution which can be sampled from
    """
    @property
    @abstractmethod
    def dim(self) -> int:
        """
        Returns:
            - Dimensionality of the distribution
        """
        pass
        
    @abstractmethod
    def sample(self, num_samples: int) -> torch.Tensor:
        """
        Args:
            - num_samples: the desired number of samples
        Returns:
            - samples: shape (batch_size, dim)
        """
        pass

class LabeledSampleable(ABC):
    """
    Distribution which can be sampled from
    """
    @abstractmethod
    def sample(self, num_samples: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            - num_samples: the desired number of samples
        Returns:
            - samples: b d
            - labels: b
        """
        pass

class Density(ABC):
    """
    Distribution with tractable density
    """
    @abstractmethod
    def log_density(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns the log density at x.
        Args:
            - x: shape (batch_size, dim)
        Returns:
            - log_density: shape (batch_size, 1)
        """
        pass

class Gaussian(torch.nn.Module, Sampleable, Density):
    """
    Multivariate Gaussian distribution
    """
    def __init__(self, mean: torch.Tensor, cov: torch.Tensor):
        """
        mean: shape (dim,)
        cov: shape (dim,dim)
        """
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("cov", cov)

    @property
    def dim(self) -> int:
        return self.mean.shape[0]

    @property
    def distribution(self):
        return D.MultivariateNormal(self.mean, self.cov, validate_args=False)

    def sample(self, num_samples) -> torch.Tensor:
        return self.distribution.sample((num_samples,))
        
    def log_density(self, x: torch.Tensor):
        return self.distribution.log_prob(x).view(-1, 1)

    @classmethod
    def isotropic(cls, dim: int, std: float) -> "Gaussian":
        mean = torch.zeros(dim)
        cov = torch.eye(dim) * std ** 2
        return cls(mean, cov)

class GaussianMixture(torch.nn.Module, Sampleable, Density):
    """
    Two-dimensional Gaussian mixture model, and is a Density and a Sampleable. Wrapper around torch.distributions.MixtureSameFamily.
    """
    def __init__(
        self,
        means: torch.Tensor,  # nmodes x data_dim
        covs: torch.Tensor,  # nmodes x data_dim x data_dim
        weights: torch.Tensor,  # nmodes
    ):
        """
        means: shape (nmodes, 2)
        covs: shape (nmodes, 2, 2)
        weights: shape (nmodes, 1)
        """
        super().__init__()
        self.nmodes = means.shape[0]
        self.register_buffer("means", means)
        self.register_buffer("covs", covs)
        self.register_buffer("weights", weights)

    @property
    def dim(self) -> int:
        return self.means.shape[1]

    @property
    def distribution(self):
        return D.MixtureSameFamily(
                mixture_distribution=D.Categorical(probs=self.weights, validate_args=False),
                component_distribution=D.MultivariateNormal(
                    loc=self.means,
                    covariance_matrix=self.covs,
                    validate_args=False,
                ),
                validate_args=False,
            )

    def log_density(self, x: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(x).view(-1, 1)

    def sample(self, num_samples: int) -> torch.Tensor:
        return self.distribution.sample(torch.Size((num_samples,)))

    @classmethod
    def random_2D(
        cls, nmodes: int, std: float, scale: float = 10.0, x_offset: float = 0.0, seed = 0.0
    ) -> "GaussianMixture":
        torch.manual_seed(seed)
        means = (torch.rand(nmodes, 2) - 0.5) * scale + x_offset * torch.Tensor([1.0, 0.0])
        covs = torch.diag_embed(torch.ones(nmodes, 2)) * std ** 2
        weights = torch.ones(nmodes)
        return cls(means, covs, weights)

    @classmethod
    def symmetric_2D(
        cls, nmodes: int, std: float, scale: float = 10.0, x_offset: float = 0.0
    ) -> "GaussianMixture":
        angles = torch.linspace(0, 2 * np.pi, nmodes + 1)[:nmodes]
        means = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1) * scale + torch.Tensor([1.0, 0.0]) * x_offset
        covs = torch.diag_embed(torch.ones(nmodes, 2) * std ** 2)
        weights = torch.ones(nmodes) / nmodes
        return cls(means, covs, weights)


class MoonsDistribution(torch.nn.Module, Sampleable, Density):
    """
    Two-dimensional Double Moons distribution.
    """
    def __init__(self, noise: float = 0.05):
        super().__init__()
        # Registramos el ruido como buffer para que PyTorch gestione su dispositivo (.to)
        self.register_buffer("noise", torch.tensor(noise, dtype=torch.float32))
        
    @property
    def dim(self) -> int:
        return 2
        
    def sample(self, num_samples: int) -> torch.Tensor:
        # make_moons genera numpy arrays en CPU
        data, _ = make_moons(n_samples=num_samples, noise=self.noise.item())
        data = (torch.tensor(data, dtype=torch.float32) - 0.5) * 2.0
        # Lo enviamos al dispositivo donde resida este módulo
        return data.to(self.noise.device)

    def log_density(self, x: torch.Tensor) -> torch.Tensor:
        """
        Aproxima la densidad calculando la distancia mínima al manifold base (sin ruido).
        """
        # Generamos un esqueleto denso de las lunas (sin ruido) para calcular distancias
        with torch.no_grad():
            base_samples, _ = make_moons(n_samples=5000, noise=0.0)
            base_samples = (torch.tensor(base_samples, dtype=torch.float32) - 0.5) * 2.0
            base_samples = base_samples.to(x.device)
            
        # Distancia al cuadrado al punto más cercano de la curva
        dist_sq = torch.cdist(x, base_samples).min(dim=1).values**2
        
        # Densidad logarítmica Gaussiana
        log_prob = -0.5 * dist_sq / (self.noise**2) - torch.log(self.noise * torch.sqrt(torch.tensor(2 * np.pi)))
        return log_prob.view(-1, 1)


class SpiralDistribution(torch.nn.Module, Sampleable, Density):
    """
    Two-dimensional Spiral distribution.
    """
    def __init__(self, turns: float = 2.0, noise: float = 0.1):
        super().__init__()
        # Registramos los parámetros como buffers
        self.register_buffer("turns", torch.tensor(turns, dtype=torch.float32))
        self.register_buffer("noise", torch.tensor(noise, dtype=torch.float32))
        
    @property
    def dim(self) -> int:
        return 2
        
    def sample(self, num_samples: int) -> torch.Tensor:
        device = self.noise.device
        theta = torch.sqrt(torch.rand(num_samples, device=device)) * (2 * torch.pi * self.turns)
        r = theta / (2 * torch.pi * self.turns) 
        
        x = r * torch.cos(theta)
        y = r * torch.sin(theta)
        
        gaussian_noise = torch.randn(num_samples, 2, device=device) * self.noise
        data = torch.stack([x, y], dim=1) + gaussian_noise
        
        return data * 3.0

    def log_density(self, x: torch.Tensor) -> torch.Tensor:
        """
        Aproxima la densidad calculando la distancia mínima a la curva de la espiral.
        """
        device = x.device
        
        t = torch.linspace(0, 1, 5000, device=device)
        theta = torch.sqrt(t) * (2 * torch.pi * self.turns)
        r = t
        spiral_points = torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=1) * 3.0
        
        # Distancia al cuadrado al punto más cercano de la curva
        dist_sq = torch.cdist(x, spiral_points).min(dim=1).values**2
        
        # Densidad logarítmica Gaussiana
        log_prob = -0.5 * dist_sq / (self.noise**2) - torch.log(self.noise * torch.sqrt(torch.tensor(2 * np.pi)))
        return log_prob.view(-1, 1)


class UNETSampleable(ABC):
    """
    Distribution which can be sampled from
    """ 
    @abstractmethod
    def sample(self, num_samples: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            - num_samples: the desired number of samples
        Returns:
            - samples: shape (batch_size, ...)
            - labels: shape (batch_size, label_dim)
        """
        pass
    

class MNISTSampler(nn.Module, UNETSampleable):
    """
    Sampleable wrapper for the MNIST dataset (Unconditional)
    """
    def __init__(self):
        super().__init__()
        self.dataset = MNIST(
            root='./data',
            train=True,
            download=True,
            transform=transforms.Compose([
                transforms.Resize((32, 32)),
                transforms.ToTensor(),
                transforms.Normalize((0.1305,), (0.2891,)),
            ])
        )
        self.dummy = nn.Buffer(torch.zeros(1))

    def sample(self, num_samples: int) -> torch.Tensor:
        """
        Args:
            - num_samples: the desired number of samples
        Returns:
            - samples: shape (batch_size, 1, 32, 32)
        """
        if num_samples > len(self.dataset):
            raise ValueError(f"num_samples exceeds dataset size: {len(self.dataset)}")

        indices = torch.randperm(len(self.dataset))[:num_samples]
        samples = [self.dataset[i][0] for i in indices]
        samples = torch.stack(samples).to(self.dummy.device)
        
        return samples


class IsotropicGaussian(nn.Module, UNETSampleable):
    """
    Sampleable wrapper around torch.randn
    """
    def __init__(self, shape: List[int], std: float = 1.0):
        """
        shape: shape of sampled data
        """
        super().__init__()
        self.shape = shape
        self.std = std
        self.dummy = nn.Buffer(torch.zeros(1)) # Will automatically be moved when self.to(...) is called...
        
    def sample(self, num_samples) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.std * torch.randn(num_samples, *self.shape).to(self.dummy.device)