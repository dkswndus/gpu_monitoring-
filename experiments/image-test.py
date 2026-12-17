#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from torch.autograd import Variable
from torchvision import datasets, transforms, models
import numpy as np
import os
from PIL import Image


# In[7]:


print(torch.__version__)
#!pip install pynvml
#!pip install wandb


# In[8]:


import psutil

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'{device} is available')

from pynvml import *

def print_gpu_utilization():
    nvmlInit()
    handle = nvmlDeviceGetHandleByIndex(0)
    info = nvmlDeviceGetMemoryInfo(handle)
    print(f"GPU memory occupied: {info.used//1024**2} MB.")

def print_summary(result):
    print(f"Time: {result.metrics['train_runtime']:.2f}")
    print(f"Samples/second: {result.metrics['train_samples_per_second']:.2f}")
    print_gpu_utilization()


# In[9]:

import subprocess

subprocess.run(["nvidia-smi", "-L"])
print("System infomation")

print("CPU Count ", os.cpu_count())
# Getting usage of virtual_memory in GB ( 4th field)
print('RAM Total (GB):', psutil.virtual_memory()[0]/1000000000)
print('RAM Available (GB):', psutil.virtual_memory()[1]/1000000000)

print_gpu_utilization()

print("\nPython version", sys.version)
print("Pytorch version", torch.__version__)
print("Cuda Version", torch.version.cuda)


# In[10]:


print("Clear GPU memory")
torch.cuda.empty_cache()

print("current precision settings:")
print(f"TF32 for matmul: {torch.backends.cuda.matmul.allow_tf32}")
print(f"TF32 for cudnn: {torch.backends.cudnn.allow_tf32}")

# Change to FP32 
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

print(f"TF32 for matmul: {torch.backends.cuda.matmul.allow_tf32}")
print(f"TF32 for cudnn: {torch.backends.cudnn.allow_tf32}")


# In[11]:


img = Image.open('/root/ai-lab/archive/archive/seg_train/seg_train/buildings/10006.jpg')
size = img.size
print("Size of the Original image:", size)


# In[12]:


train_dir = '/root/ai-lab/archive/archive/seg_train/seg_train'
test_dir = '/root/ai-lab/archive/archive/seg_test/seg_test'

transform = transforms.Compose([
                 transforms.Resize((150,150)),
                 transforms.ToTensor(),
                 transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))]
)

trainset = datasets.ImageFolder(train_dir, transform=transform)
testset = datasets.ImageFolder(test_dir, transform=transform)

train_data = torch.utils.data.DataLoader(trainset, batch_size=32, shuffle=True, 
                                        pin_memory=False, num_workers=2,prefetch_factor=2)
test_data = torch.utils.data.DataLoader(testset, batch_size=8, shuffle=False, 
                                         pin_memory=False, num_workers=2, prefetch_factor=2)


# In[13]:


class Net(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 128, kernel_size=(3,3), padding=1)
        self.act1 = nn.ReLU()
        self.conv2 = nn.Conv2d(128, 256, kernel_size=(3,3), padding=1)
        self.act2 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 2))
        self.conv3 = nn.Conv2d(256, 512, kernel_size=(3,3), padding=1)
        self.act3 = nn.ReLU()
        self.conv4 = nn.Conv2d(512, 512, kernel_size=(3,3), padding=1)
        self.act4 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=(2, 2))
        self.conv5 = nn.Conv2d(512, 512, kernel_size=(3,3), padding=1)
        self.act5 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 2))
        self.flat = nn.Flatten()
        self.fc1 = nn.Linear(18*18*512, 128)
        self.act6 = nn.ReLU()
        self.fc2 = nn.Linear(128, 6)

    def forward(self, x): 
        x = self.act1(self.conv1(x))
        x = self.act2(self.conv2(x))
        x = self.pool1(x)
        x = self.act3(self.conv3(x))
        x = self.act4(self.conv4(x))
        x = self.pool2(x)
        x = self.act5(self.conv5(x))
        x = self.pool3(x)
        x = self.flat(x)
        x = self.act6(self.fc1(x))
        x = self.fc2(x)
        return x

net = Net().to(device)


# In[14]:


#from torchsummary import summary
#summary(net, input_size=(3,150,150))
#print(2804614 * 4)


# In[15]:


criterion = nn.CrossEntropyLoss()
#optimizer = optim.SGD(net.parameters(), lr=1e-3, momentum=0.9)
#optimizer = optim.Adam(net.parameters(), lr=1e-4)
optimizer = optim.Adam(net.parameters(), lr=1e-5)


# In[16]:


from tqdm import tqdm

def model_train(model, data_loader, loss_fn, optimizer, device):

    model.train()

    running_loss = 0
    corr = 0

    prograss_bar = tqdm(data_loader)

    # mini-batch train
    for img, lbl in prograss_bar:
        # image, label load
        img, lbl = img.to(device), lbl.to(device)

        # Gradient initialization 
        optimizer.zero_grad()

        # Forward Propagation
        output = model(img)

        # loss calculation
        loss = loss_fn(output, lbl)

        # Back Propagation - calculate partial derivative 
        loss.backward()

        # Updat gradient 
        optimizer.step()

        _, pred = output.max(dim=1)

        corr += pred.eq(lbl).sum().item()

        running_loss += loss.item() * img.size(0)

    acc = corr / len(data_loader.dataset)

    # train_loss, train_acc
    return running_loss / len(data_loader.dataset), acc


# In[17]:


def model_evaluate(model, data_loader, loss_fn, device):

    model.eval()

    with torch.no_grad():

        corr = 0
        running_loss = 0

        # evaluation per batch 
        for img, lbl in data_loader:
            # data load 
            img, lbl = img.to(device), lbl.to(device)

            # Forward Propagation
            output = model(img)
            _, pred = output.max(dim=1)

            corr += torch.sum(pred.eq(lbl)).item()

            running_loss += loss_fn(output, lbl).item() * img.size(0)

        acc = corr / len(data_loader.dataset)

        # val_loss, val_acc
        return running_loss / len(data_loader.dataset), acc


# In[18]:


import time
#start_time = time.time()

#num_epochs = 5
#min_loss = np.inf

#for epoch in range(num_epochs):
#    # Model Training
#    # train loss and train accuracy
#    train_loss, train_acc = model_train(net, train_data, criterion, optimizer, device)

#    # vali loss and val accuracy 
#    val_loss, val_acc = model_evaluate(net, test_data, criterion, device)   

    # Print result from Epoch
#    print(f'epoch {epoch+1:02d}, loss: {train_loss:.5f}, acc: {train_acc:.5f}, val_loss: {val_loss:.5f}, val_accuracy: {val_acc:.5f}')
#print("Training finished, took {:.2f}s".format(time.time() - start_time))


# In[21]:


import wandb
wandb.login()

project = "my-awesome-project"

# Dictionary with hyperparameters
config = {
    'epochs' : 60,
    'lr' : 0.00001
}

with wandb.init(project=project, config=config) as run:
    # Training code here
    # Log values to W&B with run.log()
    for epoch in range(run.config["epochs"]):
    # Model Training
    # train loss and train accuracy
        train_loss, train_acc = model_train(net, train_data, criterion, optimizer, device)

    # vali loss and val accuracy 
        val_loss, val_acc = model_evaluate(net, test_data, criterion, device)   

        run.log({"train accuracy": train_acc, "train loss" : train_loss})
    # Print result from Epoch
#    print(f'epoch {epoch+1:02d}, loss: {train_loss:.5f}, acc: {train_acc:.5f}, val_loss: {val_loss:.5f}, val_accuracy: {val_acc:.5f}')
#print("Training finished, took {:.2f}s".format(time.time() - start_time))
#    run.log({"accuracy": 0.9, "loss": 0.1})
#        run.log({"train accuracy": train_acc, "train loss" : train_loss})
print("Training Done")


# In[5]:


print(torch.__version__)


# In[31]:


#mport torch
torch.cuda.is_available()
x = torch.rand(5, 3)
print(x)


# ## 변경 내용
# ### 기존 버전 정보
# - $ pip list | grep torch
# - torch                              2.7.1+cu128
# - torchaudio                         2.7.1+cu128
# - torchvision                        0.22.1+cu128
# 
# ### 수정 버전 정보
# - $ pip list | grep torch 
# - torch                              2.10.0+cu128
# - torchaudio                         2.10.0+cu128
# - torchvision                        0.25.0+cu128

# In[ ]:


arch_list = torch.cuda.get_arch_list()
print(f"현재 지원 아키텍처: {arch_list}")


# In[19]:


get_ipython().system('pip install wandb')


# In[22]:


get_ipython().system('pip install wandb --upgrade')


# In[ ]:




