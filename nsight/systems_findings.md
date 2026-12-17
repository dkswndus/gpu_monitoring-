# Nsight Systems에서 확인한 BF16 CNN 학습 현상 3가지

[분석한 보고서](systems/single_BF16_20261216_133244.nsys-rep) · H100 NVL GPU 0 · BF16 AMP · 10 Epoch · GPU Metrics 10 kHz

| 발견한 현상 | 원인과 근거 | 결론 |
|---|---|---|
| ① 18.77~22.44초에 CUDA 커널 실행이 끊김 | 첫 검증용 DataLoader 워커 두 개가 이 구간에 시작됐다. 별도 재현에서도 워커 시작에 3.25~3.34초가 걸렸다. | 약 3.67초의 공백은 첫 검증 데이터를 준비하는 과정에서 발생했다. 워커 초기화가 주원인으로 보인다. |
| ② 약 13.5초마다 GR Active, SM Issue, Tensor Active가 함께 하락 | 세 지표가 낮아지는 시점이 학습에서 검증으로 전환되는 시점과 일치했다. 검증에서는 배치가 32에서 8로 줄고 역전파가 생략된다. | 작업이 바뀌면서 반복되는 패턴이다. 이 하락만으로 서버 성능 저하를 판단하기 어렵다. |
| ③ 학습 중 GR Active는 93.60%, Tensor Active는 32.93% | GPU 연산 엔진이 활동하는 동안에도 연산 종류에 따라 Tensor Core 사용량이 달라질 수 있다. | Systems에서 두 지표의 차이를 확인했다. 연산별 원인은 Compute에서 대표 커널을 비교해 검증한다. |

## 어떤 사진을 보면 되나?

**아래 그래프 한 장에서 왼쪽의 빨간 음영 ① → 일정한 간격으로 내려가는 세 선 ② → 학습 중 주황색과 초록색 선의 높이 차이 ③ 순서로 본다.**

![BF16 전체 실행 구간의 GR Active, SM Issue, Tensor Active 100ms 평균과 첫 검증 전 커널 공백](systems/plots/overview_gr_issue_tensor.png)

| 항목 | 사진에서 볼 위치 | Nsight Systems에서 근거를 확인할 화면 |
|---|---|---|
| ① 첫 검증 전 공백 | 18.77~22.44초 빨간 음영에서 세 선이 바닥까지 내려간다. | Timeline View에서 18~23초를 확대한다. 메인 Python의 CUDA HW → Kernel 공백과 pt_data_worker 두 개(PID 3877183, 3877291)의 첫 활동을 같은 시간축에서 비교한다. |
| ② 반복 하락 | 35.80~36.89초를 시작으로 세 선이 약 1초씩 낮아진 뒤 회복한다. | 34~38초를 확대한다. GPU Metrics → SM Instructions를 펼치고 GR Active, SM Issue, Tensor Active를 CUDA API의 동기화 시점과 대조한다. |
| ③ 활동률 차이 | 25~35초의 평탄한 학습 구간에서 주황색 GR Active와 초록색 Tensor Active를 비교한다. | GPU Metrics → GR Active와 SM Instructions → Tensor Active를 함께 본다. CUDA HW → Kernel에서 당시 실행한 커널을 확인한다. |

그래프는 100ms 평균이다. 표의 93.60%와 32.93%는 첫 Epoch과 검증을 제외한 2~10 Epoch 학습 구간의 원시 샘플 평균이다. ①의 워커 시작 시점은 위 그래프에 표시되지 않으므로 원인 설명에는 18~23초의 Timeline View가 가장 유용하다.
