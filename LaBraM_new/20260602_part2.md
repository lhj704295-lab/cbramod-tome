# LaBraM × ToMe 추가 작업 내용 (2026-06-02 후반)

> Part 1 (`작업내용_20260602.md`) 에서 이어지는 내용.
> Part 1은 기본 추론 스크립트, 초기 ToMe 적용, Training-aware ToMe까지 다룸.

---

## 1. 작업 개요

| 주제 | 내용 |
|------|------|
| 동적 r 스케줄링 | 균등·증가·감소형 inflection 파라미터 추가 |
| 커스텀 그룹 스케줄링 | 레이어별 r을 직접 지정하는 `--custom_schedules` 지원 |
| Fast ToMe 구현 | CLS attention 기반 token pruning으로 오버헤드 절감 |
| 오버헤드 분석 | 연산별 μs 단위 병목 프로파일링 |
| 배치 크기별 성능 비교 | BS=64·128·256 전수 비교 |
| 논문 가능성 검토 | 현재 결과로 논문 작성 가능 여부 분석 |
| 초기 버그 원인 규명 | r=4에서 accuracy 0.7583 → 0.8125 차이의 원인 |

---

## 2. 수정된 파일

| 파일 | 변경 내용 |
|------|----------|
| `test_tuev_inference.py` | `--tome_inflection` 인수 추가, r 스케줄 출력 |
| `test_tome_performance.py` | `--tome_inflection`, `--custom_schedules` 추가, `label` 기반 테이블 출력 개선 |
| `ToMe/tome/patch/labram.py` | `FastToMeAttention`, `FastToMeBlock`, `apply_patch_fast` 추가 |
| `ToMe/tome/patch/__init__.py` | `apply_patch_fast` export 추가 (필요 시) |

### 임시 벤치마크 스크립트 (실험용)

| 파일 | 목적 |
|------|------|
| `bench_fast_tome.py` | Fast ToMe vs 표준 ToMe TUEV 비교 |
| `bench_fast_tome_tuab.py` | Fast ToMe 커스텀 스케줄 TUAB 비교 |
| `bench_fast_tome_half.py` | 초기 4블록 보존 + 후반 8블록 균등 비교 |

---

## 3. 동적 r 스케줄링

### `parse_r` 활용 방식

ToMe 내장 `parse_r(num_layers, r)` 은 `int`, `tuple(r, inflection)`, `list` 세 가지를 지원:

```python
parse_r(12, 4)          # [4,4,4,4,4,4,4,4,4,4,4,4]  균등
parse_r(12, (4, +1.0))  # [0,0,1,2,2,3,4,5,5,6,7,8]  증가형
parse_r(12, (4, -1.0))  # [8,7,6,5,5,4,3,2,2,1,0,0]  감소형
parse_r(12, [0,0,0,0,4,4,4,4,6,6,6,6])               # 직접 지정
```

### `--tome_inflection` 인수

```bash
python test_tuev_inference.py --tome_r 8 --tome_inflection 0.0   # 균등
python test_tuev_inference.py --tome_r 8 --tome_inflection 1.0   # 증가형
python test_tuev_inference.py --tome_r 8 --tome_inflection -1.0  # 감소형
```

### 스케줄별 비교 결과 (TUEV, BS=128)

| 스케줄 | r 배분 | Accuracy | Balanced Acc | 처리량 |
|--------|:------:|:--------:|:------------:|:------:|
| 기준 | — | 0.8126 | 0.6597 | 4,368 |
| 균등 r=8 | [8×12] | 0.8097 | 0.6287 | 5,534 ×1.27 |
| 증가형 r=8 | [0,1,2,4,5,7,8,10,11,13,14,16] | 0.8151 | 0.6483 | 4,521 ×1.03 |
| 감소형 r=8 | [16,14,13,11,10,8,7,5,4,2,1,0] | 0.8084 | 0.5742 | 5,761 ×1.32 |

**결론**: 증가형은 정확도 보존, 감소형은 속도 극대화, 균등은 중간.

---

## 4. 커스텀 그룹 스케줄링

### `--custom_schedules` 사용법

```bash
python test_tome_performance.py \
    --datasets TUEV TUAB \
    --tome_r 0 4 8 \
    --custom_schedules "0,0,0,0,4,4,4,4,6,6,6,6" "0,0,0,0,4,4,4,4,8,8,8,8"
```

### 핵심 구현

```python
# test_tome_performance.py
def _compact_schedule(schedule):
    # [0,0,0,0,4,4,4,4,6,6,6,6] → "0×4→4×4→6×4"
    ...

def compute_tokens_from_schedule(n_initial, schedule):
    n = n_initial
    for r_i in schedule:
        n -= min(r_i, (n-1)//2)   # cls 보호
    return n
```

### 커스텀 스케줄 비교 결과 (표준 ToMe, TUEV+TUAB, BS=128)

#### TUEV

| 스케줄 | 잔여 토큰 | Accuracy | Balanced Acc | Cohen κ | F1 | 처리량 |
|--------|:--------:|:--------:|:------------:|:-------:|:--:|:------:|
| 기준 | 116 | 0.8126 | 0.6597 | 0.6441 | 0.8234 | 4,368 |
| 균등 r=8 | 20 | 0.8097 | 0.6287 | 0.6312 | 0.8187 | 5,534 ×1.27 |
| 증가형 r=8 | 25 | 0.8155 | 0.6503 | 0.6443 | 0.8241 | 4,691 ×1.07 |
| **커스텀 0×4→4×4→8×4** | **68** | **0.8142** | **0.6589** | **0.6445** | **0.8241** | 4,299 ×0.98 |

#### TUAB

| 스케줄 | 잔여 토큰 | PR-AUC | ROC-AUC | Accuracy | 처리량 |
|--------|:--------:|:------:|:-------:|:--------:|:------:|
| 기준 | 231 | 0.8266 | 0.8534 | 0.7938 | 1,886 |
| 균등 r=8 | 135 | 0.8253 | 0.8514 | 0.7917 | 2,002 ×1.06 |
| 증가형 r=8 | 140 | **0.8279** | **0.8534** | **0.7938** | 1,797 ×0.95 |
| **커스텀 0×4→4×4→8×4** | **183** | **0.8266** | 0.8532 | 0.7936 | 1,741 ×0.92 |

---

## 5. ToMe 오버헤드 분석

### 연산별 μs 단위 프로파일링 (B=128, N=116, r=8)

| 연산 | 시간 | 비중 |
|------|:----:|:----:|
| ① L2 정규화 | 44.6 μs | 11% |
| **② 유사도 행렬 a@b^T (N²)** | **133.6 μs** | **32%** |
| ③ argsort | 43.3 μs | 11% |
| ④ topk (argsort 대체) | 30.7 μs | 7% |
| ⑤ gather | 14.4 μs | 4% |
| **⑥ scatter_reduce** | **98.9 μs** | **24%** |
| **⑦ 전체 (bipartite 1블록)** | **411.2 μs** | — |

**주요 병목**: 유사도 행렬(32%) + scatter_reduce(24%) = 전체의 56%

---

## 6. Fast ToMe 구현 (`apply_patch_fast`)

### 설계 원칙

표준 ToMe의 3대 병목을 제거:

| | 표준 ToMe | Fast ToMe |
|--|-----------|-----------|
| 토큰 유사도 계산 | k.mean(heads) + L2 + a@b^T | attn[:, :, 0, :].mean(heads) **재활용** |
| 토큰 선택 | argsort | **topk** |
| 토큰 처리 | scatter_reduce (병합) | **gather (탈락)** |
| size 추적 | 필요 (prop_attn) | 불필요 |

### 핵심 코드 (`ToMe/tome/patch/labram.py`)

```python
class FastToMeAttention(Attention):
    """
    CLS 토큰 attention 가중치를 metric으로 반환.
    이미 계산된 attn 행렬을 재활용 → 추가 GEMM 없음.
    """
    def forward(self, x, ...):
        ...
        attn = attn.softmax(dim=-1)
        ...
        # 기존: return x, k.mean(1)        → 별도 유사도 계산 필요
        # 변경: return x, attn             → 이미 계산된 attention 재활용
        return x, attn


class FastToMeBlock(Block):
    """
    CLS attention 기반 topk 탈락 → scatter_reduce 없음.
    """
    def forward(self, x, ...):
        x_attn, attn_weights = self.attn(self.norm1(x), ...)
        ...
        r = self._tome_info["r"].pop(0)
        if r > 0:
            # CLS attention 상위 (N-r)개 토큰만 유지
            cls_score = attn_weights[:, :, 0, :].mean(dim=1)
            cls_score[:, 0] = float('inf')           # cls 보호
            _, keep_idx = cls_score.topk(N-r, dim=1, sorted=False)
            keep_idx = keep_idx.sort(dim=1).values
            x = x.gather(1, keep_idx.unsqueeze(-1).expand(-1, -1, C))
        ...


def apply_patch_fast(model):
    """경량 패치 적용 함수."""
    ...
```

### 성능 비교 (TUEV, BS=128)

| 설정 | Accuracy | Balanced Acc | 처리량 | 속도 향상 | GPU 메모리 |
|------|:--------:|:------------:|:------:|:---------:|:----------:|
| 기준 | 0.8126 | 0.6597 | 4,389 | — | 240.5 MB |
| 표준 ToMe r=8 [균등] | 0.8076 | 0.6261 | 5,247 | ×1.20 | 230.4 MB |
| **Fast ToMe r=8 [균등]** | 0.7958 | 0.5202 | **6,756** | **×1.54** | 230.4 MB |
| **Fast ToMe [0×4→4×8]** | **0.8069** | **0.6483** | 4,650 | ×1.06 | 234.0 MB |

#### Fast ToMe TUAB 결과 (주목)

| 설정 | PR-AUC | ROC-AUC | 처리량 | 메모리 |
|------|:------:|:-------:|:------:|:------:|
| 기준 | 0.8266 | 0.8534 | 1,890 | 624.0 MB |
| 표준 ToMe r=8 [균등] | 0.8257 | 0.8516 | 1,998 ×1.06 | **682.8 MB ↑** |
| Fast ToMe r=8 [균등] | **0.8284** | 0.8520 | **2,330 ×1.23** | 613.9 MB |
| Fast ToMe [0×4→6×8] | **0.8298** | **0.8546** | 1,972 ×1.04 | 617.6 MB |

**표준 ToMe는 size 추적 버퍼 때문에 메모리가 오히려 증가(+58 MB)하는 현상 발견.**

---

## 7. 배치 크기별 ToMe 효과 비교

### TUEV 처리량 (samples/sec)

| r | BS=64 | BS=128 | BS=256 |
|:-:|:-----:|:------:|:------:|
| 0 | 4,049 | 4,368 | 4,476 |
| 4 | 2,963 (×0.73) | 4,448 **(×1.02)** | 4,747 **(×1.06)** |
| 8 | 3,709 (×0.92) | 5,534 **(×1.27)** | 6,155 **(×1.38)** |

**결론: 배치가 클수록 GPU 활용률이 높아져 ToMe 효과가 극대화.**

---

## 8. 속도 향상이 제한적인 구조적 이유

### LaBraM-base FLOP 분해 (N=116)

| 연산 | FLOP | 비중 |
|------|:----:|:----:|
| QKV 프로젝션 | 13.9 M | 22.8% |
| **Attention (N²)** | **5.4 M** | **8.8%** |
| Output 프로젝션 | 4.6 M | 7.6% |
| **MLP** | **37.1 M** | **60.8%** |

Attention은 전체의 **8.8%** 에 불과. ToMe가 Attention을 줄여도 나머지 91.2% (선형 연산)는 그대로.  
→ 이론적 FLOP 절감 ≈ 20%, 실제 속도 향상은 배치가 충분히 클 때만 유효.

---

## 9. 논문 가능성 검토

### 현재 결과의 문제점

| 문제 | 내용 |
|------|------|
| TUEV 정확도 손실 큼 | Fast ToMe r=8 균등: Balanced Acc -0.14 |
| 방법론 신규성 부족 | CLS attention pruning = EViT(2022), DynamicViT(2021) 기존 연구 존재 |
| 통계적 유의성 없음 | 단일 시드 실험 |
| Training-aware 결과 없음 | Post-hoc 적용만 수행 |

### 논문 작성을 위한 최소 보완 사항

1. Training-aware ToMe fine-tuning 실행 → 성능 격차 해소 확인
2. 3회 이상 반복 실험 → 평균 ± 표준편차 보고
3. EViT, DynamicViT 와 동일 조건 비교

---

## 10. 초기 버그 원인 규명 (accuracy 0.7583 → 0.8125)

### 버그 발생 원인

`labram_base_patch200_200` 은 `qk_norm=partial(nn.LayerNorm, eps=1e-6)`으로 등록되어 있어,  
모델은 Q·K에 LayerNorm을 적용한 상태로 학습됨.  
그런데 `ToMeAttention` 최초 구현에서 `q_norm`/`k_norm` 적용 코드가 누락.

```python
# 버그 (최초 구현)
q = q * self.scale          # q_norm 미적용
attn = q @ k.transpose(-2, -1)  # k_norm 미적용

# 수정 후
q = self.q_norm(q)          # ← LayerNorm 적용
k = self.k_norm(k)          # ← LayerNorm 적용
q = q * self.scale
attn = q @ k.transpose(-2, -1)
```

### 영향 수치

| k 상태 | 토큰 유사도 mean | std | max |
|--------|:---------------:|:---:|:---:|
| k_raw (버그) | -0.003 | 0.252 | 0.775 |
| k_normed (수정) | 0.955 | 0.017 | 0.990 |

### 결과 비교

| | 버그 있는 상태 | 수정 후 |
|--|:------------:|:-------:|
| Accuracy | **0.7583** | **0.8125** |
| Balanced Acc | **0.4092** | **0.6552** |

**Training-aware ToMe 구현 중 gradient 미전달 문제 발견 → 버그 수정 → 이후 모든 실험은 정상값 사용.**

---

## 11. 최종 권장 설정 요약

### TUEV (초기 토큰 116개, 6-class)

| 목표 | 권장 설정 | Balanced Acc | 처리량 |
|------|----------|:------------:|:------:|
| 정확도 최우선 | 기준 (ToMe 없음) | 0.6597 | 4,389 |
| 균형 | Fast ToMe [0×4→4×8] | 0.6483 | 4,650 ×1.06 |
| 속도 우선 | 표준 ToMe r=8 [균등] | 0.6261 | 5,247 ×1.20 |
| 속도 극대화 | Fast ToMe r=8 [균등] | 0.5202 | 6,756 ×1.54 |

### TUAB (초기 토큰 231개, binary)

| 목표 | 권장 설정 | PR-AUC | 처리량 |
|------|----------|:------:|:------:|
| 정확도 최우선 | Fast ToMe [0×4→6×8] | **0.8298** (+0.0032) | 1,972 ×1.04 |
| 균형 | Fast ToMe r=8 [균등] | 0.8284 | 2,330 ×1.23 |
| 속도 우선 | Fast ToMe r=8 [균등] | 0.8284 | 2,330 ×1.23 |

---

## 12. 주요 코드 참조

```
LaBraM/
├── test_tuev_inference.py        ← --tome_inflection 추가
├── test_tome_performance.py      ← --tome_inflection, --custom_schedules 추가
├── results/
│   ├── tome_analysis_bs64.json
│   ├── tome_analysis_bs128.json
│   ├── tome_analysis_bs256.json
│   └── tome_grouped_schedule.json
└── ToMe/tome/patch/
    └── labram.py                 ← FastToMeAttention, FastToMeBlock, apply_patch_fast 추가
                                     (총 417줄, 9개 함수/클래스)
```
