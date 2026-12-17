# In[1]: 라이브러리 선언 , 디렉토리 설정
import os
import sys
import time
import subprocess

import psutil
from pynvml import *
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

PRECISIONS = ('FP32', 'TF32', 'FP16', 'BF16')
EPOCHS = 3
DEVICE = torch.device('cuda:0')
train_dir = '/root/ai-lab/archive/archive/seg_train/seg_train'
test_dir = '/root/ai-lab/archive/archive/seg_test/seg_test'


# In[2]: GPU 정보 
def print_gpu_utilization():
    nvmlInit()
    try:
        handle = nvmlDeviceGetHandleByIndex(0)
        info = nvmlDeviceGetMemoryInfo(handle)
        print(f"GPU memory occupied: {info.used//1024**2} MB.")
    finally:
        nvmlShutdown()


# In[3]: 시스템 정보 
def print_system_info():
    print(f'{DEVICE} is available')
    subprocess.run(['nvidia-smi', '-L'], check=True)
    print("System information")
    print('CPU Count:', os.cpu_count())
    print('RAM Total (GB):', psutil.virtual_memory().total / 1e9)
    print('RAM Available (GB):', psutil.virtual_memory().available / 1e9)
    print('Python:', sys.version)
    print('PyTorch:', torch.__version__)
    print('CUDA:', torch.version.cuda)
    print('GPU:', torch.cuda.get_device_name(DEVICE))
    print_gpu_utilization()


# In[4]: GPU 캐시 해제 및 정밀도 설정
def clear_gpu_memory():
    print("Clear GPU memory")
    torch.cuda.empty_cache()


def set_precision(precision):
    torch.backends.cuda.matmul.allow_tf32 = precision == 'TF32'
    torch.backends.cudnn.allow_tf32 = precision == 'TF32'
    return {'FP16': torch.float16, 'BF16': torch.bfloat16}.get(precision)


# In[5]: Dataset and DataLoader
def load_data():
    transform = transforms.Compose([
        transforms.Resize((150, 150)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    trainset = datasets.ImageFolder(train_dir, transform=transform)
    testset = datasets.ImageFolder(test_dir, transform=transform)

    options = dict(num_workers=2, pin_memory=False, prefetch_factor=1,
                   multiprocessing_context='spawn', persistent_workers=True)
    
    train_data = DataLoader(trainset, batch_size=32, shuffle=True,
                            generator=torch.Generator().manual_seed(42), **options)
    test_data = DataLoader(testset, batch_size=8, shuffle=False,
                           generator=torch.Generator().manual_seed(43), **options)
    return train_data, test_data


# In[6]: CNN model

class Net(nn.Module):
    """Original cnn_test(2).ipynb architecture."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 128, kernel_size=3, padding=1)
        self.act1 = nn.ReLU()
        self.conv2 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.act2 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.act3 = nn.ReLU()
        self.conv4 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.act4 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.conv5 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.act5 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2)
        self.flat = nn.Flatten()
        self.fc1 = nn.Linear(18 * 18 * 512, 128)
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


# In[7]: Model training
def model_train(model, loader, criterion, optimizer, amp_dtype, scaler):
    model.train()
    loss_sum = torch.zeros((), device=DEVICE)
    correct = torch.zeros((), dtype=torch.int64, device=DEVICE)

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
            outputs = model(images)
            loss = criterion(outputs, labels)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        # Accumulate on GPU to avoid synchronizing CPU/GPU at every batch.
        loss_sum += loss.detach() * labels.size(0)
        correct += (outputs.detach().argmax(dim=1) == labels).sum()

    count = len(loader.dataset)
    return loss_sum.item() / count, 100 * correct.item() / count


# In[8]: Model evaluation
@torch.no_grad()
def model_evaluate(model, loader, criterion):
    model.eval()
    loss_sum = torch.zeros((), device=DEVICE)
    correct = torch.zeros((), dtype=torch.int64, device=DEVICE)
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        loss_sum += criterion(outputs, labels) * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum()

    count = len(loader.dataset)
    return loss_sum.item() / count, 100 * correct.item() / count


# In[9]: 실험 실행 및 성능 측정
def run(precision):
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    clear_gpu_memory()
    amp_dtype = set_precision(precision)
    print(f'Precision: {precision} | TF32: {precision == "TF32"} | AMP dtype: {amp_dtype}')
    train_data, test_data = load_data()
    model = Net().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler('cuda') if precision == 'FP16' else None

    torch.cuda.reset_peak_memory_stats(DEVICE)
    train_time = val_time = 0.0
    for epoch in range(EPOCHS):
        set_precision(precision)
        torch.cuda.synchronize()
        start = time.perf_counter()
        train_loss, train_acc = model_train(model, train_data, criterion,
                                            optimizer, amp_dtype, scaler)
        torch.cuda.synchronize()
        train_time += time.perf_counter() - start

        set_precision('FP32')
        start = time.perf_counter()
        val_loss, val_acc = model_evaluate(model, test_data, criterion)
        torch.cuda.synchronize()
        val_time += time.perf_counter() - start
        print(f'Epoch {epoch+1}/{EPOCHS} | Train Loss {train_loss:.4f} | '
              f'Train Acc {train_acc:.2f}% | Val Loss {val_loss:.4f} | Val Acc {val_acc:.2f}%')

    print(f'Training Time: {train_time:.2f} s | Validation Time: {val_time:.2f} s')
    print(f'Peak Allocated: {torch.cuda.max_memory_allocated(DEVICE) / 1024**3:.2f} GiB')
    print(f'Peak Reserved: {torch.cuda.max_memory_reserved(DEVICE) / 1024**3:.2f} GiB')


# In[10]: 정밀도별 독립 프로세스 실행
if __name__ == '__main__':
    if len(sys.argv) == 1:
        for precision in PRECISIONS:
            subprocess.run([sys.executable, __file__, precision], check=True)
            if precision != PRECISIONS[-1]:
                time.sleep(6)
    elif len(sys.argv) == 2 and sys.argv[1] in PRECISIONS:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU required')
        if sys.argv[1] == 'BF16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 not supported')
        print_system_info()
        run(sys.argv[1])
    else:
        raise SystemExit('Usage: python image_test_aligned.py [FP32|TF32|FP16|BF16]')
