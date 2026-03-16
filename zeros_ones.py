
import torch
from torch.cpu import is_available

"""
Top 3 errorit pytorchis:
1. Tensorid ei ole oiges datatypes
2. Tensorid ei ole oiges kujus
3. Tensorid ei ole oigel seadmel
"""
#Create a tensor of all zeros
zeros = torch.zeros(size=(3,4))
print(zeros)

ones = torch.ones(size=(3,4))
print(ones)

#Default data type - default float32
print(torch.dtype)


"""Tensor range and tensors-like"""
one_to_ten= torch.arange(start=1,end=1000, step=77)
print(one_to_ten)

#creating tensors like
ten_zeros = torch.zeros_like(input=one_to_ten)
print(ten_zeros)

ten_ones = torch.ones_like(input=one_to_ten)
print(ten_ones)

"""Tensor datatypes"""
#float 32 tensor - default
#Mida vaiksem on bitid, seda vahem ruumi votavad andmed, seda kiiremad on arvutused - enam jaolt 32 ja 16 bit susteemid
float_32_tensor = torch.tensor([3.0, 6.0, 9.0],
                               dtype=None, #What datatype is the tensor(float 32, float 16, etc - bits, precision)
                               device=None, #default "CPU", 'cuda'. Tensorite omavahel suhtluseks peavad olema sama device pealt. Ehk kas CPU, GPU v]i TPU, GPu on voimsam kui cpu
                               requires_grad=False) #pytorch tracks gradiens - later on.
print(float_32_tensor.dtype)
#float 16 tensor
float_16_tensor = float_32_tensor.type(torch.half)
print(float_16_tensor.dtype)

print(float_32_tensor)
print(float_16_tensor)
#Peaks andma errori, aga monede operatsioonidega tootab. Peab lihtsalt teadma, et kui erinevad datatyped, siis voib errori visata
print(float_16_tensor*float_32_tensor)

int_32_tensor= torch.tensor([3,6,9])
print(int_32_tensor)

print(int_32_tensor*float_32_tensor)

"""
Getting information for tensors
1. Tensorid ei ole oiges datatypes - et saada tensori datatype 'tensor.dtype'
2. Tensorid ei ole oiges kujus - et saada tensori shape 'tensor.shape'
3. Tensorid ei ole oigel seadmel - et saada tensori device 'tensor.device'
"""

#Test tensor errotie jaoks
some_tensor =torch.randn(2, 10,1000, dtype=torch.float16)
print(some_tensor.mean())

#Detailide saamine - Tensor attributes
print(f'Tensor datatype: {some_tensor.dtype}')
some_tensor = some_tensor.half()
print(f'Tensor datatype halfed: {some_tensor.dtype}')
print(f'Tensor shape: {some_tensor.shape}') #sama mis size
print(f'Tensor device: {some_tensor.device}')

"""

rand() - vaartused 0-1
randn() - -lopmatus kuni lopmatus, arvude keskmine on ligilahedal 0-le
enam jaolt on suurimad arvud 3 ja -3. Oleneb maatriksi suurusest
"""


