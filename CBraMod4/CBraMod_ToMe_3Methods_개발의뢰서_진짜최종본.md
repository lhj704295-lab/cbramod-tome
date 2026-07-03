# CBraMod용 Training-aware Token Merging 개발 의뢰서 (최종본)

> 본 문서는 LaBraM의 다음 세 가지 실험에 대응되는 CBraMod 실험만 구현·비교하기 위한 최종 개발 의뢰서이다.
>
> 1. Standard ToMe  
> 2. Fast Merge  
> 3. Spatial Fast Merge

---

## 1. 개발 목적

기존 LaBraM에서 다음 세 가지 Token Merging 방식에 대해 성능 유지 또는 향상과 처리 속도 개선을 확인하였다.

1. **Standard ToMe**
2. **Fast Merge**
3. **Spatial Fast Merge**

이번 개발의 목적은 위 세 방식을 CBraMod의 구조에 맞게 적용하여, 서로 다른 EEG foundation model에서도 동일한 정확도–효율 개선 경향이 나타나는지 검증하는 것이다.

본 개발은 CBraMod에 가능한 모든 병합 방식을 탐색하는 것이 아니라, **LaBraM의 세 가지 실험에 대응되는 CBraMod 실험을 최소한의 조건으로 구현·비교하는 것**을 목표로 한다.

---

## 2. 공통 구현 원칙

CBraMod의 hidden representation은 다음과 같은 채널×시간 구조를 가진다.

```text
[B, C, N, D]

B: Batch size
C: EEG channel 수
N: 채널별 time patch 수
D: Embedding dimension
```

CBraMod는 Spatial Attention과 Temporal Attention을 분리하여 처리하므로, 전체 토큰을 무작위로 flatten하여 병합하지 않는다.

본 실험에서는 세 방식의 직접 비교를 위해 **Spatial-axis merging을 공통 기본 방식으로 사용**한다.

- 동일한 channel merge assignment를 모든 time patch에 동일하게 적용
- 병합된 channel token은 이후 Transformer block에서도 유지
- 병합 시 각 현재 channel token이 대표하는 원본 channel 수를 `size_ch`로 추적
- 반복 병합 시 size-weighted average 적용
- ToMe는 추론 시점에만 적용하지 않고, fine-tuning과 evaluation 모두에서 동일하게 적용
- Standard ToMe와 Fast 계열 모두 동일한 최종 channel reduction ratio와 layer schedule 사용
- Standard ToMe와 Fast Merge에는 spatial prior를 사용하지 않음
- Spatial Fast Merge에만 TCP bipolar montage prior를 사용

병합 수는 LaBraM의 절대 `r` 값을 그대로 사용하지 않고, CBraMod의 초기 채널 수를 기준으로 한 **최종 누적 channel reduction ratio**로 관리한다.

### 2.1 Token Merging 적용 위치

선택된 Transformer layer에서는 Criss-Cross Attention 계산이 완료되고 attention residual이 반영된 이후 Token Merging을 수행한다.

병합된 representation은 동일 layer의 FFN과 이후 Transformer layer에 전달한다.

```text
LayerNorm
→ Criss-Cross Attention
→ Attention residual addition
→ Token Merging
→ LayerNorm
→ FFN
→ FFN residual addition
```

이를 통해 병합이 적용된 현재 layer의 FFN부터 줄어든 channel 수로 계산되도록 한다.

Attention key와 attention-received score는 해당 layer의 병합 이전 attention 계산 결과에서 추출한다.

### 2.2 Size 및 원본 채널 추적 구조

Spatial-axis merging에서는 다음 구조를 사용한다.

```text
feature: [B, C_current, N, D]
size_ch: [B, C_current]
```

`size_ch[b, c]`는 현재 channel token 하나가 원본 channel 몇 개를 대표하는지를 의미한다.

Feature에 가중치를 적용할 때는 다음과 같이 확장한다.

```text
size_ch[:, :, None, None]
→ [B, C_current, 1, 1]
```

고정 크기 head를 유지하기 위해 final unmerge가 필요한 경우에는 `size_ch`와 별도로 다음 구조를 추적한다.

```text
source_map: [B, C_current, C_initial]
```

`source_map[b, c, k] = 1`은 현재 token `c`가 원본 channel `k`를 대표함을 의미한다.

초기 상태:

```text
size_ch = 1
source_map = identity matrix
```

병합 시:

- `size_ch`는 합산
- `source_map`은 logical OR 또는 합산 후 0/1 변환
- 하나의 원본 channel이 두 개 이상의 현재 token에 중복 포함되지 않도록 검증

### 2.3 Classification Head 처리 방식

Token Merging 구현 전에 현재 사용하는 CBraMod 파인튜닝 코드의 classification head 구조를 확인하고 아래 규칙에 따라 처리한다.

#### 경우 A: Global average pooling 구조

예:

```text
[B, C, N, D]
→ channel/time 축 평균
→ [B, D]
→ classifier
```

이 경우 기존 평균 pooling을 size-weighted pooling으로 대체한다.

```text
weight       = size_ch[:, :, None, None]
weighted_sum = (feature * weight).sum(dim=(1, 2))
total_weight = size_ch.sum(dim=1) * N
pooled       = weighted_sum / total_weight[:, None].clamp_min(1e-8)
```

`size_ch=1`이고 병합이 없을 때 기존 average pooling과 수치적으로 동일해야 한다.

#### 경우 B: Flatten 후 고정 크기 MLP 구조

예:

```text
[B, C, N, D]
→ flatten
→ [B, C×N×D]
→ MLP
```

이 경우 기존 head 구조를 변경하지 않고, 마지막 Transformer block 이후 `source_map`을 이용해 원래 `[C_initial, N]` 위치로 한 번만 unmerge한 뒤 기존 head에 입력한다.

```text
[B, C_current, N, D]
→ source_map 기반 final unmerge
→ [B, C_initial, N, D]
→ 기존 flatten/MLP head
```

Unmerge 시 현재 token 값을 해당 token이 대표하는 모든 원본 channel 위치에 복제한다.

이 unmerge는 classification head 직전에 한 번만 수행하며, Transformer 내부의 토큰 감소 효과는 그대로 유지한다.

최종 확인한 head 구조와 적용 방식을 README 및 결과 보고서에 기록한다.

---

## 3. 공통 실험 조건 선정

세 병합 방법을 비교하기 전에 Standard ToMe만 사용하여 공통 조건을 최소한으로 선정한다.

### 3.1 최종 누적 압축률 후보

다음 두 조건만 비교한다.

```text
20% target final channel reduction
30% target final channel reduction
```

`final_channel_reduction_ratio`는 layer당 감소율이 아니라 **전체 병합 과정이 끝난 뒤의 최종 누적 감소율**을 의미한다.

```text
C_initial = 최초 channel 수
C_target  = round(C_initial × (1 - target_reduction_ratio))
R_total   = C_initial - C_target
```

예:

```text
C_initial = 16

Target 20%:
C_target = 13
R_total = 3
Actual reduction = 18.75%

Target 30%:
C_target = 11
R_total = 5
Actual reduction = 31.25%
```

실제 달성 압축률은 다음과 같이 계산한다.

```text
actual_reduction_ratio
= 1 - (C_target / C_initial)
```

실험명에는 target reduction ratio를 사용할 수 있으나, 결과표와 로그에는 target 및 actual reduction ratio를 모두 기록한다.

로그 출력 항목:

```text
Target reduction ratio
Actual reduction ratio
Initial channels
Final channels
R_total
```

### 3.2 Layer별 병합 Schedule

`R_total`은 선택된 전체 layer에 분배한다.

예를 들어 12개 Transformer layer에서 후반부에 병합하는 경우:

```text
R_total = 3
[0,0,0,0,0,0,0,0,0,1,1,1]

R_total = 5
[0,0,0,0,0,0,0,1,1,1,1,1]
```

다음 두 schedule 유형만 비교한다.

```text
전체 Transformer layer에 균등 분산
후반 6개 Transformer layer에 분산
```

두 조건 모두 다음을 만족해야 한다.

```text
sum(merge_schedule) = R_total
```

최종 channel 수와 actual reduction ratio도 동일해야 한다.

### 3.3 공통 조건 확정

Standard ToMe pilot에서 성능과 처리량의 균형이 가장 좋은 target reduction ratio와 layer schedule 하나를 선택한다.

이후 Fast Merge와 Spatial Fast Merge에서는 압축률과 layer schedule을 다시 탐색하지 않고, 확정된 동일 조건을 그대로 사용한다.

단, Fast Merge 또는 Spatial Fast Merge가 공통 조건에서 baseline 대비 뚜렷하게 낮은 성능을 보이는 경우, 해당 방법에 한해 최대 2개의 대안 schedule만 sanity check로 추가할 수 있다.

이 경우:

- 공통 schedule 결과는 반드시 본 비교표에 유지
- 대안 schedule 결과는 supplementary 또는 추가 실험으로 별도 보고
- 대안 schedule을 사용한 이유와 설정을 반드시 기록
- 대안 schedule 결과를 공통 조건 결과와 혼합해 직접 비교하지 않음

---

## 4. 실험 1: CBraMod Standard ToMe

LaBraM Standard ToMe에 대응하는 방식이다.

### 4.1 병합 Metric

- Spatial Attention의 key 사용
- Multi-head key는 head 축 평균
- time patch 축 평균을 통해 channel별 metric 생성
- Cosine similarity 사용

```text
Spatial key
[B, H, C, N, Dh]

Head 평균
[B, C, N, Dh]

Time patch 평균
[B, C, Dh]
```

### 4.2 Bipartite Source/Destination 분할

현재 channel token 순서에 대해 deterministic alternating split을 사용한다.

```text
source A      = current_tokens[::2]
destination B = current_tokens[1::2]
```

이 분할은 bipartite matching을 위한 계산상 분할이며, 인접성 또는 좌우 대칭성을 보존하는 spatial prior로 해석하지 않는다.

첫 병합 이후에도 현재 token 순서에 대해 동일한 alternating split 규칙을 적용한다.

### 4.3 Bipartite Matching 규칙

Standard ToMe는 **similarity-ranked bipartite source-to-destination merging**으로 구현한다.

- 각 source token은 최대 하나의 destination token에만 병합
- 한 layer에서 병합되는 source token 수는 `r_l`
- 서로 다른 source token이 동일 destination token에 병합되는 것은 허용
- destination reuse를 허용하므로 결과적으로 한 destination이 여러 source를 흡수할 수 있음
- `r_l`은 source group 크기를 초과할 수 없음

```text
r_l ≤ |A|
```

조건을 만족하지 않으면 실행을 중단하고 오류를 출력한다.

### 4.4 Size-weighted 병합

Destination token `j`에 source token 집합 `{i1, i2, ...}`이 병합되는 경우:

```text
new_value_j
= (size_j × value_j + Σ_k size_ik × value_ik)
  / (size_j + Σ_k size_ik)

new_size_j
= size_j + Σ_k size_ik
```

`source_map`을 사용하는 경우 destination의 source map에도 병합된 원본 channel 집합을 누적한다.

병합된 token은 동일 layer의 FFN과 이후 Transformer block으로 전달한다.

---

## 5. 실험 2: CBraMod Fast Merge

LaBraM Fast Merge에 대응하는 importance-guided many-to-one 병합 방식이다.

### 5.1 Attention-received Importance 계산

CBraMod에는 CLS token이 없으므로 Spatial Attention의 attention-received score를 사용한다.

Spatial attention map:

```text
[B, H, N, C, C]
```

각 channel이 다른 channel query들로부터 받은 attention을 집계한다.

- diagonal self-attention 제외
- query 축 평균
- head 축 평균
- time patch 축 평균
- 결과 shape: `[B, C]`

```text
Spatial attention map
→ diagonal 제거
→ query 축 평균
→ head/time 평균
→ Channel importance [B, C]
```

Attention-received importance는 sample별로 `[0,1]` 범위로 min-max normalization 한다.

```text
attention_norm
= (attention_importance - min)
  / (max - min + eps)
```

### 5.2 Anchor 수와 압축률

각 layer의 `r_l`은 공통 schedule에서 정한 해당 layer 병합 수다.

```text
현재 channel 수: C_current
해당 layer 병합 수: r_l

하위 r_l개 importance channel
→ low-importance merge candidates

상위 C_current - r_l개
→ anchors
```

최소 1개의 anchor가 남도록 다음 조건을 만족해야 한다.

```text
r_l ≤ C_current - 1
```

조건을 만족하지 않으면 실행을 중단하고 오류를 출력한다.

### 5.3 Importance-guided Many-to-one 병합

- 중요도가 높은 channel은 anchor로 유지
- 중요도가 낮은 channel은 제거하지 않고 가장 유사한 anchor에 병합
- 대상 anchor는 attention key cosine similarity로 결정
- 여러 low-importance token이 하나의 anchor에 병합될 수 있음
- 하나의 low-importance token은 정확히 하나의 anchor에만 병합
- 동일한 channel assignment를 모든 time patch에 적용

Anchor `j`에 low-importance token 집합 `{i1, i2, ...}`이 병합되는 경우:

```text
new_value_j
= (size_j × value_j + Σ_k size_ik × value_ik)
  / (size_j + Σ_k size_ik)

new_size_j
= size_j + Σ_k size_ik
```

누적 연산은 `scatter_add_` 등의 방식으로 구현한다.

`source_map`을 사용하는 경우 anchor의 source map에도 병합된 원본 channel 집합을 누적한다.

---

## 6. 실험 3: CBraMod Spatial Fast Merge

LaBraM Spatial Fast Merge에 대응하는 방식이다.

Fast Merge의 normalized attention importance에 TCP bipolar montage 기반 spatial prior를 추가한다.

### 6.1 Importance 결합

Attention importance와 spatial prior는 결합 전에 모두 `[0,1]` 범위로 맞춘다.

```text
attention_norm ∈ [0,1]
spatial_prior ∈ [0,1]

final_importance
= alpha × attention_norm
+ (1 - alpha) × spatial_prior
```

기본 `alpha`는 LaBraM 실험과 동일하게 `0.3`으로 고정한다.

```text
Attention weight = 0.3
Spatial prior weight = 0.7
```

여러 alpha 값은 추가로 탐색하지 않는다.

### 6.2 TCP Bipolar Montage Prior

Spatial prior는 TCP bipolar montage 채널 구조를 반영한다.

- 좌우 대칭 관계
- 체인 내부 인접 관계
- 체인 경계 또는 보호 대상 channel
- 매핑되지 않은 channel은 neutral prior 사용

Spatial prior는 외부 config 파일로 관리한다.

예:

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
→ anchor로 보호될 가능성이 높음

낮은 spatial_prior
→ 병합 후보가 될 가능성이 높음
```

본 실험의 spatial prior는 channel 간 병합 pair를 직접 결정하는 pairwise similarity가 아니라, 각 channel이 anchor로 유지되어야 할 중요도를 나타내는 **channel-level protection score**로 사용한다.

Low-importance channel이 어느 anchor에 병합될지는 Fast Merge와 동일하게 attention key cosine similarity로 결정한다.

가능한 경우 LaBraM Spatial Fast Merge에서 사용한 spatial score mapping을 동일한 channel 의미에 맞게 재사용한다.

새로운 heuristic score를 임의로 설계하지 않고, 사용할 mapping과 점수 근거를 README에 명시한다.

### 6.3 병합 후 Spatial Prior 갱신

Spatial Fast Merge를 여러 layer에서 반복 적용하므로, 병합된 현재 token의 spatial prior도 함께 갱신한다.

Anchor `j`에 channel 집합 `{i1, i2, ...}`이 병합되는 경우:

```text
new_prior_j
= (size_j × prior_j + Σ_k size_ik × prior_ik)
  / (size_j + Σ_k size_ik)
```

새로운 heuristic을 추가하지 않기 위해 feature 병합과 동일한 size-weighted average를 사용한다.

갱신된 prior는 다음 병합 layer에서 현재 token의 protection score로 사용한다.

---

## 7. 최종 비교 실험

데이터셋별로 다음 네 조건을 비교한다.

| ID | Method |
|---|---|
| B0 | CBraMod Baseline |
| C2 | CBraMod Standard ToMe |
| C3 | CBraMod Fast Merge |
| C4 | CBraMod Spatial Fast Merge |

C2, C3, C4는 다음 조건을 동일하게 유지한다.

- 동일 target final channel reduction ratio
- 동일 actual final channel reduction ratio
- 동일 layer별 `r_l` schedule
- 동일 Spatial-axis merging
- 동일 pretrained checkpoint
- 동일 데이터 split
- 동일 seed
- 동일 optimizer, learning rate, epoch
- 동일 classifier 및 head 처리 방식
- 동일 best checkpoint 선정 기준

방법별 차이는 다음뿐이다.

| Method | Token selection / matching |
|---|---|
| Standard ToMe | Key similarity 기반 bipartite source-to-destination merging |
| Fast Merge | Attention importance 기반 anchor selection + key similarity 병합 |
| Spatial Fast Merge | Attention importance + normalized spatial prior 기반 anchor selection + key similarity 병합 |

---

## 8. Training-aware Fine-tuning

모델 실행 순서는 다음과 같이 구성한다.

```text
CBraMod 모델 생성
→ Pretrained checkpoint 로드
→ Token Merging 모듈 적용
→ Optimizer 생성
→ Merging이 활성화된 상태로 fine-tuning
→ 동일 설정으로 validation/test
```

Evaluation 시 fine-tuning에 사용한 병합 방법, 압축률, layer schedule을 동일하게 적용해야 한다.

---

## 9. 필수 설정 인자

예시:

```bash
--merge_method none
--merge_method bipartite
--merge_method importance
--merge_method spatial_importance

--final_channel_reduction_ratio 0.2
--merge_schedule "0,0,0,0,0,0,0,0,0,1,1,1"
--spatial_alpha 0.3
--spatial_prior_config "./configs/tcp_spatial_prior.json"
```

실행 전에 다음을 검증한다.

```text
sum(merge_schedule) = R_total
```

불일치 시 실행을 중단하고 오류를 출력한다.

---

## 10. 기록할 결과

### 10.1 성능 지표

TUEV:

- Accuracy
- Balanced Accuracy
- Cohen’s Kappa
- Weighted F1

TUAB:

- PR-AUC
- ROC-AUC
- Accuracy
- Balanced Accuracy

### 10.2 효율 지표

- 초기 channel 수
- Layer별 channel 수
- Target channel reduction ratio
- Actual channel reduction ratio
- 최종 channel 수
- 전체 patch token 수 변화
- Batch throughput
- Batch size 1 latency
- Peak GPU memory
- Epoch당 학습 시간
- 전체 fine-tuning 시간

속도 측정 시 다음 조건을 함께 기록한다.

- GPU 모델
- PyTorch/CUDA 버전
- Batch size
- AMP 사용 여부
- Warm-up 횟수
- 반복 측정 횟수

---

## 11. 필수 검증 사항

### 공통

- `merge_method=none`일 때 기존 CBraMod와 출력 및 성능이 동일해야 한다.
- `final_channel_reduction_ratio=0`일 때 병합 전후 출력이 동일해야 한다.
- `sum(merge_schedule) = R_total`인지 실행 전에 검증한다.
- target 및 actual reduction ratio를 각각 계산·기록한다.
- Spatial-axis 병합 시 동일 channel assignment가 모든 time patch에 동일하게 적용되어야 한다.
- 서로 다른 batch sample 간 병합이 발생하면 안 된다.
- 병합 후 `size_ch.sum(dim=1)`이 항상 `C_initial`과 같아야 한다.
- `source_map` 사용 시 각 원본 channel은 정확히 하나의 현재 token에만 포함되어야 한다.
- 반복 병합 시 size-weighted average가 정확히 적용되어야 한다.
- Fine-tuning 과정에서 backward와 gradient 전달이 정상적으로 수행되어야 한다.
- Checkpoint 저장 및 재로드 후 동일 병합 설정으로 평가할 수 있어야 한다.
- 기본 안전 하한으로 어떤 layer에서도 channel 수가 4개 미만으로 떨어지지 않도록 검증한다.
- 위 4-channel 하한은 실험상 안전장치이며, CBraMod가 수학적으로 최소 4개 channel을 요구한다는 의미는 아니다.

### Standard ToMe

- 각 layer에서 `r_l ≤ |A|` 조건을 검증한다.
- 각 source token은 최대 하나의 destination에만 병합되어야 한다.
- 동일 destination에 여러 source가 병합되는 것은 허용한다.

### Fast Merge / Spatial Fast Merge

- 각 layer에서 `r_l ≤ C_current - 1` 조건을 검증한다.
- 하나의 low-importance token은 하나의 anchor에만 병합되어야 한다.
- 여러 low-importance token이 동일 anchor에 병합될 수 있어야 한다.
- Attention-received score 계산 시 diagonal self-attention이 실제로 제외되어야 한다.
- Query 축 집계는 기본값인 평균으로 일관되게 적용되어야 한다.

### Spatial Fast Merge

- Attention importance와 spatial prior가 결합 전에 `[0,1]`로 정규화되어야 한다.
- 매핑되지 않은 channel에는 config의 `neutral_prior`가 적용되어야 한다.
- 병합 후 spatial prior가 size-weighted average로 갱신되어야 한다.

### Head 처리

- Global pooling head인 경우 `size_ch=1`이고 병합이 없을 때 size-weighted pooling이 기존 average pooling과 수치적으로 동일해야 한다.
- Flatten head인 경우 `source_map` 추적과 final unmerge가 세 병합 방법 모두에서 정확해야 한다.
- Unmerge 후 값이 올바른 원본 channel 위치에 복원되어야 한다.

---

## 12. 개발 산출물

1. CBraMod용 공통 Token Merging 모듈
2. Standard ToMe 구현
3. Importance-guided Fast Merge 구현
4. TCP montage prior 기반 Spatial Fast Merge 구현
5. Attention key 및 attention-received score 노출 기능
6. `size_ch` 추적 및 size-weighted merge 모듈
7. Flatten head 사용 시 `source_map` 및 final unmerge 모듈
8. Global pooling head 사용 시 size-weighted pooling 모듈
9. Training-aware fine-tuning 실행 코드
10. Baseline 및 세 실험용 실행 스크립트
11. 성능·속도·메모리 결과 저장 코드
12. TCP spatial prior config
13. 단위 테스트
14. README

---

## 13. 개발 우선순위

### 1차

- Classification head 구조 확인
- 공통 `size_ch` 추적
- 필요 시 `source_map` 추적 및 final unmerge
- Training-aware fine-tuning
- Standard ToMe
- 20%/30% target 압축률 및 전체/후반 layer 최소 pilot
- 결과 및 효율 측정

### 2차

- Fast Merge
- Attention-received importance 계산
- Spatial Fast Merge
- TCP montage prior config 및 prior 갱신
- 최종 네 조건 비교

---

## 14. 완료 기준

다음 조건을 충족하면 개발 완료로 판단한다.

- Baseline, Standard ToMe, Fast Merge, Spatial Fast Merge 실행 가능
- 세 병합 방법에 동일한 target/actual 압축률과 layer schedule 적용 가능
- Training-aware fine-tuning 및 evaluation 정상 수행
- Layer별 channel 수와 실제 최종 reduction ratio 출력
- 성능, throughput, latency, GPU memory 자동 저장
- `size_ch` 추적 관련 단위 테스트 통과
- 필요 시 `source_map` 및 unmerge 단위 테스트 통과
- Attention importance 및 spatial prior 정규화 검증 통과
- Spatial prior 갱신 검증 통과
- 최소 channel 수 안전장치 검증 통과
- TUEV 또는 TUAB의 소규모 subset에서 smoke test 완료
