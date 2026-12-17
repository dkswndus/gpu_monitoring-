# 라이브러리 선언 , 디렉토리 설정 
import os
import sys
import time
import subprocess
import threading
from contextlib import contextmanager
from pathlib import Path

import psutil
import pynvml
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

PRECISIONS = ('FP32', 'TF32', 'FP16', 'BF16')
EPOCHS = 10
DEVICE = torch.device('cuda:0')
train_dir = '/root/ai-lab/archive/archive/seg_train/seg_train'
test_dir = '/root/ai-lab/archive/archive/seg_test/seg_test'


# 시스템 정보 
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
    print_gpu_memory()


# GPU 캐시 해제 및 정밀도 설정
def clear_gpu_memory():
    print("Clear GPU memory")
    torch.cuda.empty_cache()


def set_precision(precision):
    torch.backends.cuda.matmul.allow_tf32 = precision == 'TF32'
    torch.backends.cudnn.allow_tf32 = precision == 'TF32'
    return {'FP16': torch.float16, 'BF16': torch.bfloat16}.get(precision)


# Dataset and DataLoader
def load_data():
    transform = transforms.Compose([
        transforms.Resize((150, 150)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    trainset = datasets.ImageFolder(train_dir, transform=transform)
    testset = datasets.ImageFolder(test_dir, transform=transform)
    if trainset.class_to_idx != testset.class_to_idx or len(trainset.classes) != 6:
        raise ValueError('Dataset class mismatch')
    options = dict(num_workers=2, pin_memory=False, prefetch_factor=2,
                   multiprocessing_context='spawn', persistent_workers=True)
    train_data = DataLoader(trainset, batch_size=32, shuffle=True,
                            generator=torch.Generator().manual_seed(42), **options)
    test_data = DataLoader(testset, batch_size=8, shuffle=False,
                           generator=torch.Generator().manual_seed(43), **options)
    return train_data, test_data


# CNN model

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


# Model training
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


# Model evaluation
@torch.no_grad()
def model_evaluate(model, loader, criterion, amp_dtype):
    model.eval()
    loss_sum = torch.zeros((), device=DEVICE)
    correct = torch.zeros((), dtype=torch.int64, device=DEVICE)
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            outputs = model(images)
            loss = criterion(outputs, labels)
        loss_sum += loss * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum()

    count = len(loader.dataset)
    return loss_sum.item() / count, 100 * correct.item() / count


# 실험 실행 및 성능 측정 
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
    with monitor_experiment(precision) as metrics:
        for epoch in range(EPOCHS):
            torch.cuda.synchronize()
            start = time.perf_counter()
            train_loss, train_acc = model_train(model, train_data, criterion,
                                                optimizer, amp_dtype, scaler)
            torch.cuda.synchronize()
            train_time += time.perf_counter() - start

            start = time.perf_counter()
            val_loss, val_acc = model_evaluate(model, test_data, criterion, amp_dtype)
            torch.cuda.synchronize()
            val_time += time.perf_counter() - start
            print(f'Epoch {epoch+1}/{EPOCHS} | Train Loss {train_loss:.4f} | '
                  f'Train Acc {train_acc:.2f}% | Val Loss {val_loss:.4f} | Val Acc {val_acc:.2f}%')

        metrics.update({
            'cnn_runtime_seconds': train_time,
            'cnn_validation_seconds': val_time,
            'cnn_train_accuracy_percent': train_acc,
            'cnn_val_accuracy_percent': val_acc,
            'cnn_train_loss': train_loss,
            'cnn_val_loss': val_loss,
            'cnn_peak_allocated_bytes': torch.cuda.max_memory_allocated(DEVICE),
            'cnn_peak_reserved_bytes': torch.cuda.max_memory_reserved(DEVICE),
            'cnn_epochs': EPOCHS,
        })
        print(f'Training Time: {train_time:.2f} s | Validation Time: {val_time:.2f} s')
        print(f'Peak Allocated: {metrics["cnn_peak_allocated_bytes"] / 1024**3:.2f} GiB')
        print(f'Peak Reserved: {metrics["cnn_peak_reserved_bytes"] / 1024**3:.2f} GiB')


# 모니터링 · DCGM은 이 코드에서 직접 수집하지 않는다.
METRICS_DIR = Path('/var/lib/node_exporter/textfile_collector')


# 시작 시 NVML로 GPU 메모리 사용량을 한 번 조회한다.
def print_gpu_memory():
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        print(f"GPU memory occupied: {info.used//1024**2} MB.")
    finally:
        pynvml.nvmlShutdown()


# PyTorch 측정값을 Node Exporter용 .prom 파일에 기록한다.
def write_metrics(filename, labels, values):
    path = METRICS_DIR / filename
    temp = path.with_suffix('.tmp')
    temp.write_text(''.join(f'{key}{labels} {value}\n' for key, value in values.items()))
    temp.chmod(0o644)
    temp.replace(path)


def monitor_vram(precision, stop):
    labels = f'{{experiment="precision",condition="{precision}",gpu="0"}}'
    while not stop.is_set():
        write_metrics('cnn_vram_live_gpu0.prom', labels, {
            'cnn_allocated_bytes': torch.cuda.memory_allocated(DEVICE),
            'cnn_reserved_bytes': torch.cuda.memory_reserved(DEVICE),
            'cnn_vram_monitor_active': 1,
            'cnn_vram_monitor_sample_seconds': time.time(),
        })
        stop.wait(1)


@contextmanager
def monitor_experiment(precision):
    filename = f'cnn_precision_{precision}.prom'
    labels = f'{{experiment="precision",condition="{precision}"}}'
    metrics = {'cnn_run_active': 1, 'cnn_run_start_seconds': time.time()}
    write_metrics(filename, labels, metrics)
    stop = threading.Event()
    monitor = threading.Thread(target=monitor_vram, args=(precision, stop), daemon=True)
    monitor.start()
    try:
        yield metrics
    finally:
        stop.set()
        monitor.join()
        (METRICS_DIR / 'cnn_vram_live_gpu0.prom').unlink(missing_ok=True)
        metrics['cnn_run_active'] = 0
        write_metrics(filename, labels, metrics)


# 정밀도별 독립 프로세스 실행 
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
