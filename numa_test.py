import os
import csv
import sys
import time
import subprocess
import re
import signal
import tempfile
from contextlib import contextmanager
from statistics import mean

# Fix physical GPU 0 before importing PyTorch (main process only).
if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = subprocess.check_output(
        ['nvidia-smi', '-i', '0', '--query-gpu=uuid', '--format=csv,noheader'],
        text=True).strip()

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


# In[8]: GPU information
def print_gpu_utilization():
    nvmlInit()
    try:
        handle = nvmlDeviceGetHandleByIndex(0)
        info = nvmlDeviceGetMemoryInfo(handle)
        print(f"GPU memory occupied: {info.used//1024**2} MB.")
    finally:
        nvmlShutdown()


# In[9]: System information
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


# In[10]: Clear GPU memory and precision settings
def clear_gpu_memory():
    print("Clear GPU memory")
    torch.cuda.empty_cache()


def set_precision(precision):
    torch.backends.cuda.matmul.allow_tf32 = precision == 'TF32'
    torch.backends.cudnn.allow_tf32 = precision == 'TF32'
    return {'FP16': torch.float16, 'BF16': torch.bfloat16}.get(precision)


# In[12]: Dataset and DataLoader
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


# In[13]: CNN model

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


# In[16]: Model training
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


# In[17]: Model evaluation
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


# In[18]: H2D transfer benchmark (FP32 input, same as DataLoader)
def measure_h2d():
    images = torch.ones((32, 3, 150, 150), dtype=torch.float32)
    labels = torch.zeros(32, dtype=torch.int64)
    gpu_images = torch.empty_like(images, device=DEVICE)
    gpu_labels = torch.empty_like(labels, device=DEVICE)
    size = images.numel() * images.element_size() + labels.numel() * labels.element_size()

    def copy_batch():
        gpu_images.copy_(images)
        gpu_labels.copy_(labels)
        torch.cuda.synchronize()

    for _ in range(5):
        copy_batch()
    start = time.perf_counter()
    for _ in range(50):
        copy_batch()
    elapsed = time.perf_counter() - start
    return elapsed * 1000 / 50, size * 50 / elapsed / 1e9


# In[19]: NUMA placement
def show_placement():
    print(f'PID: {os.getpid()}', flush=True)
    cpu = psutil.Process().cpu_num()
    print(f'Current logical CPU: {cpu}', flush=True)
    nodes = sorted(name[4:] for name in os.listdir(f'/sys/devices/system/cpu/cpu{cpu}')
                   if name.startswith('node') and name[4:].isdigit())
    print(f'Current NUMA Node: {", ".join(nodes) or "unknown"}', flush=True)
    print(f'CPU affinity: {sorted(os.sched_getaffinity(0))}', flush=True)
    placement = subprocess.check_output(['numactl', '--show'], text=True)
    print(placement, end='')
    fields = dict(line.split(':', 1) for line in placement.splitlines() if ':' in line)
    cpu_nodes = fields.get('cpubind', '').split()
    ram_nodes = fields.get('membind', '').split()
    if (len(cpu_nodes) != 1 or len(ram_nodes) != 1
            or cpu_nodes[0] not in ('0', '1') or ram_nodes[0] not in ('0', '1')
            or fields.get('policy', '').strip() != 'bind'):
        raise RuntimeError('Run with numactl --cpunodebind=C --membind=M (C and M independently 0 or 1)')
    return cpu_nodes[0], ram_nodes[0]


# In[19-1]: PCIe and UPI monitoring
@contextmanager
def monitor_traffic():
    # Temporary logs avoid pipe blocking during training.
    with tempfile.TemporaryFile(mode='w+t') as pcie_log, tempfile.TemporaryFile(mode='w+t') as upi_log:
        processes = []
        results = {}
        try:
            for command, log in [
                (['nvidia-smi', 'dmon', '-i', '0', '-s', 't', '-d', '1'], pcie_log),
                (['stdbuf', '-oL', 'pcm', '1', '-nc'], upi_log),
            ]:
                processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
            yield results
        finally:
            for process in processes:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
            for process in processes:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            for log in (pcie_log, upi_log):
                log.seek(0)
            # Parse before temporary files close; retain only numeric samples.
            results['pcie_rx'], results['upi_rx'] = parse_traffic(pcie_log.read(), upi_log.read())


def parse_traffic(pcie_text, upi_text):
    pcie = []
    for line in pcie_text.splitlines():
        match = re.fullmatch(r'\s*0\s+(\d+(?:\.\d+)?)\s+(?:\d+(?:\.\d+)?|-)\s*', line)
        if match:
            pcie.append(float(match.group(1)) / 1000)  # MB/s -> GB/s
    # PCM human-readable byte totals, nominal 1-second intervals.
    scale = {'': 1, 'K': 1e3, 'M': 1e6, 'G': 1e9, 'T': 1e12}
    upi = [float(value) * scale[unit] / 1e9 for value, unit in re.findall(
        r'Total UPI incoming data traffic:\s*([\d.]+)\s*([KMGT]?)', upi_text)]
    # Drop the first sample, which can overlap monitor startup.
    return tuple(mean(values[1:]) if len(values) > 1 else None for values in (pcie, upi))


# In[20]: Run experiment
def run(precision):
    print('\n===== NUMA placement =====', flush=True)
    cpu_node, ram_node = show_placement()
    print(f'Precision: {precision} | Epochs: {EPOCHS}', flush=True)
    input('Press Enter to start training...')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    if precision == 'BF16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16-capable CUDA GPU required')
    print_system_info()
    clear_gpu_memory()
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    amp_dtype = set_precision(precision)
    train_data, test_data = load_data()
    model = Net().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler('cuda') if precision == 'FP16' else None
    torch.cuda.reset_peak_memory_stats(DEVICE)
    train_time = val_time = 0.0
    with monitor_traffic() as traffic:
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
    pcie_rx, upi_rx = traffic['pcie_rx'], traffic['upi_rx']
    peak_allocated = torch.cuda.max_memory_allocated(DEVICE) / 1024**3
    peak_reserved = torch.cuda.max_memory_reserved(DEVICE) / 1024**3
    h2d_ms, bandwidth = measure_h2d()
    print('\n===== NUMA Performance =====\n')
    print(f'Precision     : {precision}')
    print(f'CPU Node      : {cpu_node}')
    print(f'RAM Node      : {ram_node}')
    print('GPU           : 0')
    print(f'Epochs        : {EPOCHS}')
    print(f'Training Time : {train_time:.2f} s')
    print(f'H2D Time      : {h2d_ms:.3f} ms')
    print(f'H2D Bandwidth : {bandwidth:.3f} GB/s')
    print('PCIe RX (Avg) : ' + (f'{pcie_rx:.3f} GB/s' if pcie_rx is not None else 'N/A'))
    print('UPI RX  (Avg) : ' + (f'{upi_rx:.3f} GB/s' if upi_rx is not None else 'N/A'))
    if pcie_rx is None or upi_rx is None:
        print('Warning: insufficient traffic samples; check nvidia-smi / pcm output.')
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'numa_results_v3.csv')
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(['timestamp', 'cpu_node', 'ram_node', 'gpu', 'precision',
                             'epochs', 'training_seconds', 'validation_seconds', 'h2d_ms', 'h2d_GB_s',
                             'train_accuracy_percent', 'validation_accuracy_percent',
                             'train_loss', 'validation_loss', 'peak_allocated_GiB', 'peak_reserved_GiB',
                             'pcie_rx_avg_GB_s', 'upi_rx_avg_GB_s'])
        writer.writerow([time.strftime('%Y-%m-%d %H:%M:%S'), cpu_node, ram_node, 0, precision, EPOCHS,
                         train_time, val_time, h2d_ms, bandwidth, train_acc, val_acc,
                         train_loss, val_loss, peak_allocated, peak_reserved, pcie_rx, upi_rx])
    print(f'CSV: {path}')


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1].upper() not in PRECISIONS:
        raise SystemExit('Usage: numactl --cpunodebind=C --membind=M python numa_test.py BF16')
    run(sys.argv[1].upper())
