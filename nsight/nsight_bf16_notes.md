# BF16 분석 기록

## CASE 07 · GPU Metrics 버퍼 초과
- 이전 200 kHz 보고서에서 Record buffer overflow 및 Missing/Inconsistent Data 발생. 오류 50건, 경고 25건.
- report3.nsys-rep의 타임라인에서 10 kHz 확인. 제공된 Diagnostics Summary에서 두 오류 재발 표시 없음. 이전 Metric Set과 동일한지 미확인. 주파수 단독 효과는 미확정.
- 주 Python PID 3711955에서 CUDA 이벤트 2,475,427건, NVTX 147,897건. GPU Context Switch 4건. 주 PID는 NVTX 일부 누락 가능성 경고 1건. 다른 PID 6개에서 각각 CUDA 및 NVTX 관련 경고 4건. 이들의 역할 미확인.
- CUDA 추적은 소프트웨어 방식으로 수집. 비프로파일링 원본 실행 시간을 성능 기준으로 사용.
- 다음 확인은 정상 반복 구간에서 CUDA HW와 SM Instructions, DRAM Bandwidth의 시간축 대조. NVTX 구간 완전성과 GPU Metrics 연속성은 별도 확인 필요.

## Compute 준비
이전 확인 기준 detailed에 SchedulerStats와 WarpStateStats 미포함. SpeedOfLight, ComputeWorkloadAnalysis, MemoryWorkloadAnalysis, SchedulerStats, WarpStateStats, Occupancy, LaunchStats 선택 예정. Systems에서 반복 구간의 커널별 누적 시간과 호출 수를 확인한 후 필터 일치 호출 1회부터 수집.
CASE 03의 worker0 보고서는 Fill 2건과 BF16 복사 3건의 시간만 수집. 종료 코드 18 원인 미확정. 앞서 확인한 debug 파일은 3 epoch, workers 0이고 원본은 10 epoch, workers 2.

## CASE 08 · CUDA 및 NVTX 경고 25건 조사 중
- report3 화면에서 PID 3711955의 CUDA HW와 CUDA API 활동 확인. 3712794는 메인 프로세스의 스레드. 다른 PID는 3712534와 3712552만 일부 표시됨.
- 원본 BF16 경로에서 nvidia-smi -L을 별도 실행하고 학습·검증 DataLoader에 각각 worker 2개를 설정함. VRAM 모니터는 스레드. 각 PID의 실행 명령은 미확인.
- 다른 PID 6개의 경고 24건은 실행 명령과 역할을 대조할 예정. 메인 PID의 NVTX 경고 1건은 별도 미해결. CUDA 활동 확인만으로 전체 이벤트 수집을 보장할 수 없음.

### CASE 08 · report3 SQLite 검증
ThreadNames에서 3712553, 3712666, 3713006, 3713080은 pt_data_worker 확인(경고 16건). 3712552는 python, 3712534는 역할 미확인(8건). CUDA 커널 787,328건 모두 3711955 소속. NVTX 147,897건 중 유형 59의 147,894건 모두 종료 시각 기록, 나머지 3건은 cuDNN/cuBLAS 도메인 정보. 메인 경고 1건의 원인과 미기록 이벤트 유무는 미확정.
전체 커널 누적 176.923초 중 shortName 기준 sm80_xmma_fprop_implicit_gemm__15... 48.363초, max_pool_backward_nchw 17.624초. 전체 모델 경과 시간과 구분.

## CASE 09 · 보고서 버전 호환성
기본 CLI 2026.3.2에서 2026.6.1 보고서 변환 실패. 서버에 이미 있는 /root/.local/share/nsight_systems/nsys export -t sqlite -o report3_analysis.sqlite report3.nsys-rep 로 변환 성공.

## 파일 위치 및 재현 방법
- Systems 원본과 SQLite는 [systems](systems/)에 함께 보관한다. CASE 09 변환 명령은 이 폴더에서 실행했다면 같은 상대 경로를 사용할 수 있다. 기존 SQLite는 재사용한다.
- Compute의 기존 8개 보고서는 [compute/archive](compute/archive/)에 보관했다. 새 보고서는 compute/에 저장한다.
- Systems와 Compute는 모두 [experiments/datatype_test.py](../experiments/datatype_test.py)를 실행한다. 작업 디렉터리는 /root/ai-lab이다. [datatype_debug.py](compute/datatype_debug.py)는 CASE 03 재현용으로 보존한다.

## report3 학습과 검증 분리
원본의 매 Epoch 동기화 3회와 cudaDeviceSynchronize 30건의 종료 시각을 대응했다. 초기화 영향을 줄이기 위해 지표는 Epoch 2~10의 샘플 평균으로 비교했다. Tensor Active 최대 샘플 간격은 100.034 µs였다.

|구간|GR Active|SMs Active|SM Issue|Tensor Active|
|---|---:|---:|---:|---:|
|BF16 AMP 학습|93.73%|88.59%|45.64%|32.94%|
|FP32 검증|97.89%|89.75%|77.79%|0.40%|

Epoch 2 학습 28.765~41.102초, 검증 41.102~47.367초. 정밀도 외에도 배치와 역전파 여부가 달라 정밀도 단독 효과로 해석하지 않는다. 프로파일링 중 출력은 학습 128.05초, 검증 66.96초.
10 Epoch 전체에서 sm80_xmma_fprop_implicit_gemm__15... 48.363초는 검증에만 해당한다. 학습은 max_pool_backward_nchw 17.624초(학습 커널 누적의 15.30%) 중 grid (88,32,256)이 10.809초로 Compute 우선 대상이다. debug 실행에서 동일한 호출 순서 및 grid인지 확인 필요.

## report4_BF16 · 학습과 검증 정밀도 통일
이전 코드는 systems/report3_datatype_test.py에 보존했다. datatype_test.py는 검증에서도 학습과 동일한 AMP 및 TF32 설정을 유지한다. eval과 no_grad는 유지했다. 별도 소형 GPU 테스트에서 네 정밀도의 학습·검증 출력 자료형과 모드를 확인했다. 전체 재수집은 BF16만 수행했다.

|10 Epoch 프로파일링 결과|report3 FP32 검증|report4 BF16 AMP 검증|
|---|---:|---:|
|BF16 학습 누적|128.05초|127.81초|
|검증 누적|66.96초|14.44초|
|최종 검증 정확도|79.67%|79.63%|
|최종 검증 손실|0.5735|0.5739|

report4에서 동기화 30건으로 구분한 Epoch 2~10 샘플 평균은 학습 GR Active 93.49%, Tensor Active 32.93%, 검증 GR Active 85.75%, Tensor Active 26.05%였다. Epoch 2는 23.223~35.528초 학습, 35.528~36.616초 검증이다. Tensor Active 최대 간격 100.002 µs. 진단 오류 0건, CASE 08과 같은 유형의 경고 25건. 각 조건 1회이며 비프로파일링 성능은 별도 확인해야 한다.

프로젝트 루트에서 사용한 명령은 다음과 같다. 재수집 시 출력 이름을 바꾼다.

```bash
/root/.local/share/nsight_systems/nsys profile --trace=cuda,nvtx,cudnn,cublas --cuda-graph-trace=graph --sample=none --gpuctxsw=true --gpu-metrics-devices=0 --gpu-metrics-set=gh100 --gpu-metrics-frequency=10000 -o nsight/systems/report4_BF16 /root/ai-lab/.venv/bin/python -u /root/ai-lab/experiments/datatype_test.py BF16
```

## 단일 GPU 수집 설정
프로젝트 루트에서 `bash nsight/systems/profile_single.sh BF16`을 실행한다. 기존 GUI의 General Metrics 설정은 그대로이며 이 스크립트가 gh100-single.config를 적용한다. GPU 0, 10 kHz 유지. 1초 시험 수집에서 13개 지표 기록 확인. NVLink, CTC, 그래픽 전용 워프, SYS 클럭 및 일부 중복 단위를 제외했다. 다중 GPU 분석에는 기존 gh100 세트를 사용한다.
report4 단일 GPU 요약(정리 완료)은 기존 보고서 Epoch 2~10 학습과 검증 샘플 평균이다. 새 설정으로 모델을 다시 실행한 결과는 아니다. 지표 번호가 바뀌므로 보고서별 TARGET_INFO_GPU_METRICS의 이름을 기준으로 조회한다.

## report4 학습 커널 선정
10 Epoch 학습 구간만 집계했다. 짧은 커널 이름 기준 max_pool_backward_nchw 17.4829초(15.25%), sm90_xmma_dgrad_implicit_gemm__5... 13.1703초(11.49%), nchwToNhwcKernel 12.6592초(11.04%). 분모는 학습 커널 누적 시간이다.
첫 대상은 max_pool_backward_nchw 중 Grid (88,32,256), Block (256,1,1)이다. 4,380회 합계 10.7203초(9.35%). report4에서 Epoch 2 시작 직후 23.268195364초에 동일 이름의 1,320번째 호출이 있다. Compute에서 이름 기준 function, regex:^max_pool_backward_nchw$, skip 1319, count 1로 시작하고 Launch Statistics에서 크기를 대조한다. 디버그 복사본은 검증이 FP32라 호출 순서가 달라질 수 있다. 상세 수집 전이므로 병목 원인은 미확정이다.

## CASE 03 후속 · BF16 Pooling 역전파 수집
[Compute 보고서](compute/BF16_pool_backward.ncu-repz)에서 GPU 0, max_pool_backward_nchw<BFloat16, float, int>, Grid (88,32,256), Block (256,1,1) 일치 확인. function 이름 필터와 1319회 건너뛰기, 1건, 7개 Section, Kernel Replay 21 passes. 디버그 복사본은 3 Epoch, workers 0을 유지하고 검증도 BF16 AMP로 맞췄다. .prom은 compute/profile_metrics/로 분리했다.

SM Throughput 84.70%, Issue Slots Busy 84.70%, Achieved Occupancy 91.99%, DRAM Throughput 10.23%, sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed 0.662916%. 이 호출은 HBM 대역폭 포화보다 명령 발행 부담이 큰 양상이다. Systems 학습 커널 누적의 9.35%를 차지한 구성 중 한 건이고 전체 모델에 일반화할 수 없다. Compute Duration 2.03 ms는 모델 시간 비교에서 제외한다.

학습·검증 3회 출력과 보고서 저장 후 application exit code 18 재발. 원인 미확정. 선택 지표 smsp__pcsamp_sample_count 미수집으로 PC 샘플 기반 원인 판정은 보류한다. 다음 비교 후보는 sm90_xmma_fprop_implicit_gemm 계열 Grid (132,1,1)이다.

## CASE 10 · 단일 GPU 보고서 검증
systems/single_BF16_20261216_133244.nsys-rep 10 Epoch 완료. GPU 지표 13개 및 내장 displayRows에 NVLink 없음. 오류 0건, 경고 25건. Compute Warps in Flight 최대값이 0으로 report4와 불일치해 원인 확인 전 이 보고서의 Warp Occupancy 해석은 보류한다.

기존 report3와 report4의 보고서, SQLite, 요약 CSV는 삭제했다. 측정 결과 요약은 위 기록에 남겨 두었다.

## CASE 03 재검증 · Systems와 같은 코드로 Compute 수집
- 기준 보고서 single_BF16_20261216_133244. 두 번째 Epoch 23.557554초의 max_pool_backward_nchw 1,320번째 호출과 동일한 Grid (88,32,256), Block (256,1,1), BF16 확인.
- 실행은 프로젝트 루트에서 `bash nsight/compute/profile_pool.sh`. 서버 설치본 2026.3.1.0, application-only, 22 passes. 코드 이동 전후 SHA-256 a33b4b969072792ca34c4b333ab2d9bd700e5abf9d85dea3ee0f270ec790a218.
- [새 보고서](compute/BF16_pool_20261216_134008.ncu-repz). num_workers=2, 10 Epoch, 학습/검증 배치 32/8. 정체 없이 최종 학습 83.11%, 검증 79.63% 출력. 종료 코드 18은 재발했고 원인은 미확정이다. 프로파일링 중 측정한 모델 시간은 기준 성능에서 제외한다.
- SM 84.70%, DRAM 10.23%, Tensor 파이프 0.662854%, Achieved Occupancy 92.06%. PC 샘플 212174개. smsp__pcsamp_warps_issue_stalled_barrier_not_issued 미수집 경고로 해당 대기 원인 해석은 보류한다.

## CASE 11 · 첫 검증 전 GPU 공백
single_BF16_20261216_133244에서 18.766886초 마지막 학습 커널 종료, 18.769077초와 20.601270초에 검증 워커 3877183과 3877291 첫 CPU 실행, 22.434318초 첫 이미지 H2D(8×3×150×150×4바이트), 22.435056초 첫 검증 커널. 메인 스레드는 18.855~20.599초와 20.688~22.417초 CPU에서 내려갔다. 학습 종료 동기화부터 해당 전송 시작까지 첫 회 3667.60ms, 이후 9회 9.15~10.62ms.

[검증 로더 재현](systems/check_validation_start.py)은 모델 연산 없이 원본 검증 로더로 첫 Epoch을 소진하고 워커를 재사용했다. 단위는 초이며 start는 iter에 포함된다.

|회차|두 Process.start 합|iter|첫 next|첫 배치까지|재사용 첫 배치까지|
|---|---:|---:|---:|---:|---:|
|1|3.256458|3.260133|0.016020|3.276154|0.006237|
|2|3.249753|3.252005|0.014505|3.266511|0.006415|
|3|3.339636|3.341434|0.014555|3.355990|0.005574|

워커 최초 시작이 주원인으로 강하게 뒷받침된다. 별도 CPU 실험이라 원본 3.67초 전체를 정확히 분해한 값은 아니다. 샌드박스에서 워커 소켓이 차단되어 서버에서 다시 측정했다. 초기화 시점을 앞당길 경우 준비부터 종료까지 총시간으로 검증한다.

## 대표 커널 비교
[그래프](systems/plots/bf16_validation_kernels.png) · [재생성](compare_bf16.py) · [수집](compute/profile_conv_layout.sh) · [Compute 보고서](compute/BF16_conv_layout_20261216_160851.ncu-repz)

|호출 Grid|학습 누적 초|SM %|Tensor %|DRAM %|
|---|---:|---:|---:|---:|
|합성곱 순전파 132×1×1 (128x256x64)|10.169|87.81|87.81|8.56|
|풀링 역전파 88×32×256|10.758|84.70|0.66|10.23|
|NCHW→NHWC 176×16×32|4.608|69.55|0|55.60|

누적 시간은 Systems 학습 10회에서 짧은 커널명과 실행 크기로 집계했다. 활동률은 각 구성의 Epoch 2 대표 호출 1건이다. 합성곱과 변환은 23.543800초와 23.545188초에 대응한다. 전체 학습 커널 누적 114.880초 중 모든 크기의 풀링 역전파 17.542초, NCHW→NHWC 12.688초. 단일 호출 수치를 전체에 적용하지 않는다. CASE 03 종료 코드 18 재발, 10 Epoch 출력 및 두 호출 각각 22 passes 기록. 선택 지표 smsp__pcsamp_warps_issue_stalled_barrier_not_issued 미수집. Compute 실행 시간은 성능 비교에서 제외했다.

## Tensor Active 32.93% 산출 근거
[재현 코드](systems/explain_tensor_active.py). 최신 단일 GPU 보고서의 Epoch 2~10에서 각 첫 번째 cudaDeviceSynchronize 종료부터 두 번째 종료 직전까지 학습 111.798초를 집계했다. 10 kHz 원시 샘플 1,117,971개의 값 합계 36,818,219를 샘플 수로 나누면 32.93307%다. Epoch별 평균은 32.76~33.03%다.

|Tensor Active 구간|표본 수|비중|구간 평균|전체 평균 기여도|
|---|---:|---:|---:|---:|
|10% 미만|679389|60.77%|1.30%|0.789%p|
|10% 이상 50% 미만|52245|4.67%|27.97%|1.307%p|
|50% 이상 80% 미만|30121|2.69%|64.27%|1.732%p|
|80% 이상|356216|31.86%|91.35%|29.105%p|

구간 경계는 분포 설명용이다. Compute 대표 호출 3건은 연산별 차이를 보여주며 위 계산에는 사용하지 않았다. 100ms 그래프에는 평균화된 값이 표시된다.
