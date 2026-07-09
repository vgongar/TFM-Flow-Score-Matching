import torch
from torchvision import datasets, transforms
import numpy as np

# Se guardará en una carpeta llamada 'data'
train_dataset = datasets.MNIST(
    root='./data', 
    train=True, 
    download=True
)

test_dataset = datasets.MNIST(
    root='./data', 
    train=False, 
    download=True
)