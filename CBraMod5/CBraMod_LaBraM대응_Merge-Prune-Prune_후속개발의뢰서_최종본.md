# CBraMod용 Training-aware Token Reduction 후속 개발 의뢰서
## LaBraM 메커니즘 대응: (2) Merging, (3) Pruning, (4) Pruning

> 본 개발은 현재 진행 중인 **CBraMod + Merging 실험의 후속 개발**이다.
>
> LaBraM + ToMe의 **메커니즘 구성**을 다음과 같이 CBraMod에 대응시키는 것을 목표로 한다.
>
> | LaBraM 실험 | 원본 메커니즘 | CBraMod 대응 |
> |---|---|---|
> | (2) Standard ToMe | Merging | 기존 CBraMod Standard ToMe 결과 재사용 |
> | (3) Fast ToMe | Pruning | CBraMod Fast Prune 신규 구현 |
> | (4) Spatial Fast ToMe | Pruning | CBraMod Spatial Fast Prune 신규 구현 |
>
> 본 의뢰서에서는 기존 Standard ToMe merging을 다시 개발하거나 동일한 실험을
> 반복하지 않는다. 기존 구현·실험 조건·결과를 기준점으로 재사용하고,
> LaBraM의 (3), (4)에 대응하는 pruning 두 방법만 추가한다.

---

## 1. 개발 목적

기존 LaBraM + ToMe 실험은 다음 세 가지 메커니즘으로 구성된다.

1. **Standard ToMe**: token merging
2. **Fast ToMe**: importance 기반 token pruning
3. **Spatial Fast ToMe**: importance + spatial prior 기반 token pruning

현재 CBraMod에서는 Standard ToMe에 대응하는 merging 실험을 이미 진행하고 있다.

따라서 이번 후속 개발의 목적은 다음과 같다.

- 기존 CBraMod Standard ToMe merging 결과를 LaBraM 실험 (2)의 대응 결과로 재사용
- LaBraM 실험 (3)에 대응하는 CBraMod Fast Prune 구현
- LaBraM 실험 (4)에 대응하는 CBraMod Spatial Fast Prune 구현
- 세 방법을 동일한 CBraMod 학습·평가 조건에서 비교
- LaBraM에서 관찰된 Merging–Pruning–Spatial Pruning의 효과가 CBraMod에서도 재현되는지 검증

본 개발은 CBraMod용 token reduction 방법을 새로 전면 탐색하는 것이 아니라,
**기존 CBraMod merging 실험에 pruning 두 방법을 추가하는 최소 후속 개발**이다.

---

## 2. 기존 CBraMod + Merging 실험에서 재사용할 항목

다음 항목은 기존 개발 결과를 그대로 사용하며, 이번 개발에서 다시 구현하거나
재탐색하지 않는다.

### 2.1 재사용 대상

- CBraMod Baseline
- CBraMod Standard ToMe merging
- 사전학습 checkpoint loading
- Training-aware fine-tuning pipeline
- Dataset split
- Seed
- Optimizer 및 learning rate
- Epoch 및 scheduler
- Best checkpoint 선정 기준
- Global pooling head 및 classifier
- Token reduction 적용 layer 위치
- Target/actual reduction ratio 계산
- Layer별 reduction schedule
- Throughput, latency, GPU memory 측정 코드
- 결과 저장 형식

### 2.2 기존 결과의 역할

| ID | Method | 처리 |
|---|---|---|
| B0 | CBraMod Baseline | 기존 결과 재사용 |
| C2 | CBraMod Standard ToMe | 기존 merging 결과 재사용 |
| C3 | CBraMod Fast Prune | 신규 구현·실험 |
| C4 | CBraMod Spatial Fast Prune | 신규 구현·실험 |

기존 Standard ToMe 실험에서 최종적으로 선정한 reduction ratio와 layer schedule을
C3와 C4에도 동일하게 적용한다.

**본 문서 착수 전 다음을 실제 값으로 채워 넣는다** (추상적 서술로 남겨두지
않는다):

```text
확정된 target reduction ratio   : [기존 실험 결과에서 기입]
확정된 actual reduction ratio   : [기존 실험 결과에서 기입]
확정된 layer별 reduction schedule: [기존 실험 결과에서 기입, 예: "0,0,0,0,0,0,0,0,0,1,1,1"]
참조 문서/결과 경로              : [기존 개발의뢰서 또는 결과 파일 경로]
```

이 값이 비어 있는 상태로 개발에 착수하지 않는다 — C3/C4 구현자가 "기존
실험"을 별도로 찾아야 하는 상황을 방지하기 위함이다.

이를 통해 다음 조건을 통제한다.

```text
같은 최종 channel 수
같은 reduction schedule
같은 적용 layer
같은 학습 조건
다른 reduction mechanism
```

### 2.3 기존 결과 재사용 조건 및 재현성 확인

B0/C2 결과는 다음 조건이 C3/C4와 동일할 때만 직접 비교 결과로 재사용한다.

- dataset split 및 seed
- pretrained checkpoint
- pooling aggregation 및 classifier 구조
- optimizer, learning rate, scheduler, epoch
- best checkpoint 선정 기준
- 전처리 및 평가 코드
- 성능 지표 계산 방식

C3/C4 본 실험에 착수하기 전에 현재 코드베이스와 환경에서 B0를, 가능하면 C2도
동일한 evaluation subset으로 재실행하여 기존 기록값과 사전에 정한 오차 범위
내에서 일치하는지 확인한다.

- 불일치가 발견되면 환경 변화, 코드 변경, seed 처리 차이 등을 먼저 규명한다.
- 원인을 규명하지 않은 상태에서 기존 B0/C2와 신규 C3/C4를 직접 비교하지 않는다.
- regression check의 subset, seed, 허용 오차, 환경 정보를 README에 기록한다.
- 성능 checkpoint를 재사용하더라도 throughput, latency, peak GPU memory는
  B0/C2/C3/C4를 동일한 GPU·라이브러리·benchmark 코드에서 다시 측정한다.

### 2.4 LaBraM 결과의 적용 시점 확인

본 의뢰서는 C3/C4를 pruning이 활성화된 상태로 fine-tuning하는
**training-aware 방식**을 기준으로 한다.

개발 착수 전에 LaBraM 실험 (3), (4)의 비교 대상 결과도 training-aware 결과인지
확인하고 근거 코드 또는 실행 로그를 README에 기록한다.

LaBraM 결과가 inference-only였다면 추가 실험을 자동으로 확대하지 않고,
CBraMod 결과와 적용 시점이 다르다는 점을 결과 해석에 명시한다.

---

## 3. CBraMod 구조를 고려한 공통 설계

CBraMod hidden representation:

```text
[B, C, N, D]

B: Batch size
C: EEG channel 수
N: 채널별 time patch 수
D: Embedding dimension
```

CBraMod는 Spatial Attention과 Temporal Attention을 분리하여 처리한다.

따라서 pruning은 전체 `[C×N]` token을 임의로 제거하지 않고,
**channel-axis pruning**으로 수행한다.

공통 원칙:

- 선택된 channel index를 모든 time patch에 동일하게 적용
- sample마다 서로 다른 channel을 유지할 수 있음
- pruning 결과는 이후 Transformer block에도 지속
- fine-tuning과 evaluation에서 동일 pruning 설정 사용
- pruning은 값을 버리는 방식이며 merging 연산을 사용하지 않음
- Fast Prune과 Spatial Fast Prune에는 `size_ch`, weighted merge, `scatter_add`를 사용하지 않음
- 남은 channel token만 이후 계산에 전달

---

## 4. Token Reduction 적용 위치

기존 CBraMod Standard ToMe와 동일한 위치에 pruning을 적용한다.

```text
LayerNorm
→ Criss-Cross Attention
→ Attention residual addition
→ Token Reduction
→ LayerNorm
→ FFN
→ FFN residual addition
```

Pruning이 적용된 현재 layer의 FFN부터 줄어든 channel 수로 계산한다.

Attention map과 importance score는 해당 layer의 pruning 이전 attention 결과에서 추출한다.

---

## 5. 공통 출력 차원 및 Classification Head

B0, C2, C3, C4는 모두 `[B, D]` pooled feature를 동일한 classifier에 입력한다.
단, pooling aggregation은 각 메커니즘의 의미를 보존하기 위해 다음처럼 구분한다.

```text
[B, C_current, N, D]
→ 메커니즘별 channel/time aggregation
→ [B, D]
→ 동일 classifier
```

### Baseline 및 Pruning 계열

```text
pooled = feature.mean(dim=(1, 2))
```

### Standard ToMe

병합된 token의 대표 원본 channel 수를 반영하기 위해 기존 실험에서 사용 중인
`size_ch` 기반 weighted pooling을 그대로 사용한다.

```text
weight       = size_ch[:, :, None, None]
weighted_sum = (feature * weight).sum(dim=(1, 2))
total_weight = size_ch.sum(dim=1) * N
pooled       = weighted_sum / total_weight[:, None].clamp_min(1e-8)
```

`r=0`일 때 Baseline, Standard ToMe, Fast Prune, Spatial Fast Prune의 pooling
결과가 수치적으로 동일해야 한다.

---

## 6. 실험 1: CBraMod Fast Prune
### LaBraM 실험 (3) 대응

LaBraM Fast ToMe의 pruning 메커니즘을 CBraMod 구조에 맞게 적용한다.

### 6.1 CLS Attention 대체 기준

CBraMod에는 CLS token이 없으므로 LaBraM의 CLS attention score 대신
**Spatial Attention의 attention-received score**를 사용한다.

Attention tensor의 기준 shape:

```text
A: [B, H, N, C_query, C_key]
```

Channel `j`의 importance:

```text
I_j
= Mean_(h,n)
  [ (1 / (C_current - 1)) × Σ_(q≠j) A_(h,n,q,j) ]
```

계산 규칙:

- 마지막 두 축이 `[query, key]`인지 실제 코드에서 확인
- diagonal self-attention 제외
- 각 channel이 다른 query channel들로부터 받은 attention 평균
- head 축 평균
- time patch 축 평균
- 결과 shape: `[B, C_current]`

구현 개념:

```python
eye = torch.eye(C_current, device=attn.device, dtype=torch.bool)
masked = attn.masked_fill(eye[None, None, None], 0.0)
received = masked.sum(dim=-2) / max(C_current - 1, 1)
importance = received.mean(dim=(1, 2))
```

Importance는 sample별로 `[0,1]` 범위로 정규화한다.

```text
importance_norm
= (importance - min)
  / (max - min + eps)
```

### 6.2 Pruning 수

기존 Standard ToMe 실험에서 확정된 layer별 reduction schedule을 그대로 사용한다.

```text
현재 channel 수: C_current
해당 layer pruning 수: r_l
유지 수: keep_k = C_current - r_l
```

안전 조건:

```text
r_l ≤ C_current - 1
```

### 6.3 Channel 선택과 순서 유지

두 종류의 index를 구분한다.

```text
keep_pos
→ 현재 tensor에서 유지할 위치

original_keep_idx
→ 현재 token이 대응하는 원본 channel ID
```

초기 상태:

```text
original_keep_idx = [0,1,2,...,C_initial-1]
```

Top-k 선택 후 channel 순서를 유지하기 위해 현재 위치 기준으로 정렬한다.

```python
keep_pos = importance.topk(keep_k, dim=1).indices
keep_pos = keep_pos.sort(dim=1).values
```

이후:

```text
feature_next
= feature_current.gather(channel axis, keep_pos)

original_keep_idx_next
= original_keep_idx_current.gather(channel axis, keep_pos)
```

Importance는 유지 여부를 결정하는 데만 사용하고,
Transformer에 전달되는 channel 순서는 기존 순서를 유지한다.

### 6.4 Pruning 처리 규칙

Fast Prune은 `topk + sort + gather`만 사용한다.

- weighted merging 사용 안 함
- `size_ch` 사용 안 함
- `scatter_add` 사용 안 함
- 제거된 channel 값은 이후 계산에 사용하지 않음

### 6.5 Importance 정규화 및 동점 처리

Sample별 attention importance에서 `max - min ≤ eps`이면 모든
`attention_norm`을 0으로 설정하여 NaN 또는 임의 스케일을 방지한다.

Channel 선택 결과는 동일 입력과 동일 seed에서 항상 같아야 한다.

- Fast Prune에서 importance가 동점이면 현재 channel index가 작은 channel을 우선 유지
- `topk`의 비결정적 동점 순서에 의존하지 않고 stable sort 또는 명시적
  index 기반 tie-break를 사용
- 선택이 끝난 뒤 `keep_pos`는 다시 오름차순으로 정렬하여 기존 channel 순서를 유지

---

## 7. 실험 2: CBraMod Spatial Fast Prune
### LaBraM 실험 (4) 대응

Fast Prune의 attention importance에 TCP bipolar montage 기반 spatial prior를 추가한다.

### 7.1 Importance 결합

```text
attention_norm ∈ [0,1]
spatial_prior  ∈ [0,1]

final_importance
= alpha × attention_norm
+ (1 - alpha) × spatial_prior
```

`alpha`는 LaBraM Spatial Fast ToMe 실험에서 최종 사용한 값을 그대로 적용한다.

예:

```text
alpha = 0.3
Attention weight = 0.3
Spatial prior weight = 0.7
```

여러 alpha 값을 다시 탐색하지 않는다.

### 7.2 TCP Bipolar Montage Prior

Spatial prior는 TCP bipolar montage의 channel 구조를 반영한다.

- 좌우 대칭 관계
- 체인 내부 인접성
- 체인 경계 또는 보호 대상 channel
- 매핑되지 않은 channel은 neutral prior 사용

외부 config 예:

```json
{
  "neutral_prior": 0.5,
  "channel_scores": {
    "channel_name_1": 1.0,
    "channel_name_2": 0.7,
    "channel_name_3": 0.5
  }
}
```

Score 의미:

```text
높은 spatial_prior
→ pruning으로부터 보호될 가능성이 높음

낮은 spatial_prior
→ pruning 후보가 될 가능성이 높음
```

Spatial prior는 channel pair를 직접 선택하는 similarity가 아니라
**channel-level protection score**로 사용한다.

가능한 경우 기존 LaBraM Spatial Fast ToMe에서 사용한 spatial score mapping을
동일한 channel 의미에 맞게 재사용한다.

새로운 heuristic score를 임의로 추가하지 않고,
mapping과 점수 근거를 README에 기록한다.

### 7.3 Pruning 및 Prior 전달

Pruning 방식은 Fast Prune과 동일하다.

```text
topk
→ keep_pos 정렬
→ feature gather
→ original_keep_idx gather
```

Spatial prior도 동일한 `keep_pos`로 subset한다.

```text
spatial_prior_next
= spatial_prior_current.gather(1, keep_pos)
```

Pruning은 merging이 아니므로 spatial prior를 평균하거나 재계산하지 않는다.

Attention importance가 모두 같은 경우에는 spatial prior가 순위를 결정한다.
`final_importance`까지 동점이면 현재 channel index가 작은 channel을 우선 유지한다.

---

## 8. 최종 실험 구성

### 8.1 기존 결과 재사용

| ID | Method | 실행 여부 |
|---|---|---|
| B0 | CBraMod Baseline | 기존 결과 재사용 |
| C2 | CBraMod Standard ToMe | 기존 결과 재사용 |

### 8.2 신규 실험

| ID | Method | Mechanism |
|---|---|---|
| C3 | CBraMod Fast Prune | Pruning |
| C4 | CBraMod Spatial Fast Prune | Pruning |

최종 비교:

| ID | Method | Mechanism |
|---|---|---|
| B0 | Baseline | - |
| C2 | Standard ToMe | Merging |
| C3 | Fast Prune | Pruning |
| C4 | Spatial Fast Prune | Pruning |

C2, C3, C4는 다음 조건을 동일하게 유지한다.

- 동일 target reduction ratio
- 동일 actual reduction ratio
- 동일 layer별 reduction schedule
- 동일 Spatial-axis 처리
- 동일 pretrained checkpoint
- 동일 data split
- 동일 seed
- 동일 optimizer, learning rate, epoch
- 동일 pooled feature dimension `[B,D]` 및 동일 classifier
- 메커니즘에 맞는 aggregation 사용(C2: size-weighted, C3/C4: average)
- 동일 best checkpoint 선정 기준
- 동일 성능 및 속도 측정 환경

방법별 차이:

| Method | 판단 기준 | 처리 방식 |
|---|---|---|
| Standard ToMe | Key similarity | Bipartite merging |
| Fast Prune | Attention-received importance | Top-k pruning |
| Spatial Fast Prune | Attention-received + spatial prior | Top-k pruning |

---

## 9. LaBraM 조건 대응 원칙

본 개발의 핵심 대응은 다음과 같다.

```text
LaBraM (2) Merging
→ 기존 CBraMod Standard ToMe Merging

LaBraM (3) Pruning
→ 신규 CBraMod Fast Prune

LaBraM (4) Spatial Pruning
→ 신규 CBraMod Spatial Fast Prune
```

LaBraM의 절대 `r`은 CBraMod에 그대로 적용하지 않는다.

두 모델의 초기 token 수와 token 구조가 다르므로,
기존 CBraMod Standard ToMe에서 사용한 target/actual reduction ratio와
layer schedule을 C3와 C4에 동일하게 적용한다.

따라서 본 연구는 다음을 비교한다.

> 동일한 CBraMod reduction budget에서 LaBraM의 Merging–Pruning–Spatial
> Pruning 구조를 재현했을 때 성능과 효율 경향이 어떻게 나타나는가?

LaBraM의 각 방법별 원래 절대 `r`과 schedule을 CBraMod에 별도로 변환하는
추가 실험은 본 의뢰서의 필수 범위에 포함하지 않는다.

---

## 10. Training-aware Fine-tuning

실행 순서:

```text
CBraMod 모델 생성
→ Pretrained checkpoint 로드
→ Pruning 모듈 적용
→ Optimizer 생성
→ Pruning 활성 상태로 fine-tuning
→ 동일 설정으로 validation/test
```

Evaluation 시 fine-tuning에 사용한 pruning 방식, reduction ratio,
layer schedule을 동일하게 적용한다.

---

## 11. 필수 설정 인자

예:

```bash
--reduction_method none
--reduction_method bipartite_merge
--reduction_method importance_prune
--reduction_method spatial_prune

--final_channel_reduction_ratio 0.2
--reduction_schedule "0,0,0,0,0,0,0,0,0,1,1,1"

--spatial_alpha 0.3
--spatial_prior_config "./configs/tcp_spatial_prior.json"
```

실행 전:

```text
sum(reduction_schedule) = R_total
```

불일치 시 오류를 출력하고 실행을 중단한다.

---

## 12. 기록할 결과

### 12.1 성능 지표

TUEV:

- Accuracy
- Balanced Accuracy
- Cohen's Kappa
- Weighted F1

TUAB:

- PR-AUC
- ROC-AUC
- Accuracy
- Balanced Accuracy

### 12.2 효율 지표

- 초기 channel 수
- layer별 channel 수
- target reduction ratio
- actual reduction ratio
- 최종 channel 수
- 전체 patch token 수 변화
- Batch throughput
- Batch size 1 latency
- Peak GPU memory
- Epoch당 fine-tuning 시간
- 전체 fine-tuning 시간

### 12.3 메커니즘별 오버헤드

```text
Standard ToMe
→ similarity + matching + merge/scatter overhead

Fast Prune
→ attention importance + topk + sort + gather overhead

Spatial Fast Prune
→ attention importance + spatial score 결합 + topk + sort + gather overhead
```

속도 측정 환경:

- GPU 모델
- PyTorch/CUDA 버전
- Batch size
- AMP 사용 여부
- Warm-up 횟수
- 반복 횟수

---

## 13. 필수 검증 사항

### 공통

- `reduction_method=none`에서 기존 CBraMod와 출력 및 성능 동일
- reduction ratio가 0일 때 reduction 전후 출력 동일
- `sum(reduction_schedule) = R_total`
- target/actual reduction ratio 각각 기록
- 동일 channel 선택을 모든 time patch에 동일하게 적용
- 서로 다른 batch sample의 pruning이 섞이지 않음
- 어떤 layer에서도 channel 수가 4개 미만으로 감소하지 않음
- Training-aware fine-tuning의 backward 정상 동작
- checkpoint 저장·재로드 후 동일 설정으로 평가 가능

### Fast Prune

- `r_l ≤ C_current - 1`
- Attention tensor의 query/key 축 확인
- diagonal self-attention 제외
- non-self query 수 `C_current - 1`로 평균
- `max - min ≤ eps`일 때 `attention_norm=0` 처리
- importance 동점 시 현재 channel index 기반 deterministic tie-break 적용
- `keep_pos`를 gather 전에 현재 위치 기준 오름차순 정렬
- `original_keep_idx` 별도 추적
- 버려진 channel 값이 이후 계산에 사용되지 않음
- `size_ch`, weighted merge, `scatter_add`를 사용하지 않음

### Spatial Fast Prune

- Fast Prune 검증 항목 모두 충족
- attention importance와 spatial prior가 결합 전 `[0,1]` 범위
- 매핑되지 않은 channel에 `neutral_prior` 적용
- spatial prior를 `keep_pos`로 subset
- spatial prior를 weighted average로 갱신하지 않음
- `original_keep_idx`와 spatial prior의 channel 순서 일치
- `final_importance` 동점 시 현재 channel index 기반 deterministic tie-break 적용

### 재사용 결과 재현성 (신규)

- 현재 환경·코드베이스에서 B0(가능하면 C2도) 소규모 subset 재실행 결과가
  기존 기록값과 오차 범위 내로 일치함을 확인
- 불일치 시 원인 규명 없이 C3/C4와 직접 비교하지 않음
- 확인 결과(환경 정보 포함)를 README에 기록

### 비교 일관성

- C2, C3, C4의 최종 channel 수 동일
- C2, C3, C4의 layer별 reduction schedule 동일
- C2는 merging, C3/C4는 pruning으로 코드 레벨에서 구분
- C3/C4 코드에 merging 연산이 포함되지 않음
- 기존 B0/C2 결과와 신규 C3/C4 결과의 학습·평가 조건 동일
- B0/C2/C3/C4의 throughput·latency·GPU memory를 동일 환경에서 재측정

---

## 14. 개발 산출물

1. CBraMod Fast Prune 모듈
2. CBraMod Spatial Fast Prune 모듈
3. Spatial Attention map 노출 기능
4. Attention-received score 계산 모듈
5. `keep_pos` / `original_keep_idx` 관리 모듈
6. TCP spatial prior config
7. 기존 Training-aware fine-tuning pipeline과의 연결
8. C3/C4 실행 스크립트
9. 성능·속도·메모리 저장 코드
10. 공통 efficiency benchmark 스크립트
11. 단위 테스트
12. README

기존 Standard ToMe merging 모듈과 Baseline 구현은 신규 산출물에 포함하지 않는다.

---

## 15. 개발 우선순위

### 1차

- 기존 CBraMod merging 실험의 공통 설정 확인 (확정 비율·schedule 실제 값 기입)
- 현재 환경에서 B0/C2 재현성 regression check 및 허용 오차 기록
- Spatial Attention map shape 및 query/key 축 확인
- Attention-received score 구현·검증
- Fast Prune 구현
- Training-aware fine-tuning smoke test

### 2차

- Spatial Fast Prune 구현
- TCP montage prior config 연결
- C3/C4 전체 fine-tuning
- 기존 B0/C2와 결과 통합
- 성능 및 효율 비교

---

## 16. 완료 기준

다음 조건을 충족하면 개발 완료로 판단한다.

- 기존 B0/C2 결과를 재사용할 수 있음
- 현재 환경에서 B0/C2 regression check 통과(사전 정의한 오차 범위 내 일치)
- Fast Prune과 Spatial Fast Prune 실행 가능
- C2는 merging, C3/C4는 pruning으로 명확히 대응
- C3/C4에 기존 C2와 동일한 reduction ratio 및 schedule 적용 가능
- Training-aware fine-tuning 및 evaluation 정상 수행
- layer별 channel 수와 실제 reduction ratio 자동 출력
- 성능 자동 저장
- B0/C2/C3/C4의 throughput, latency, GPU memory를 동일 환경에서 재측정·저장
- `keep_pos`, `original_keep_idx`, deterministic tie-break 단위 테스트 통과
- Attention-received score 축 및 diagonal 제외 검증 통과
- Spatial prior subset 및 정규화 검증 통과
- 최소 channel 수 안전장치 검증 통과
- TUEV 또는 TUAB 소규모 subset smoke test 완료
