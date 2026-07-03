# LaBraM × ToMe 추가 작업 내용 (2026-06-04 후반)

> 이전 작업: `작업내용_20260604.md` (Spectral Fast ToMe, Adaptive Fast ToMe, 성능 분석)
> 오늘 후반 작업: Spatial Standard ToMe 구현, 종합 벤치마크, 결과 파일 정리

---

## 1. 작업 개요

| 주제 | 내용 |
|------|------|
| Spatial Standard ToMe 구현 | 표준 ToMe bipartite matching에 공간 prior 결합 |
| Spatial Standard ToMe 비교 | 표준 ToMe vs Spatial 표준 vs Fast vs Spatial Fast 전체 비교 |
| 4-method 종합 벤치마크 | 기준/Fast/Spectral/Spatial × 다양한 스케줄 × BS=128/256/512 |
| experimental_results.md 완성 | TUEV·TUAB 전체 결과 파일 최종 정리 |

---

## 2. 수정된 파일

| 파일 | 변경 내용 |
|------|----------|
| `ToMe/tome/patch/labram.py` | Spatial Standard ToMe 추가 (417→696→1,100+줄) |
| `experimental_results.md` | TUEV·TUAB 전체 실험 결과 (BS=128/256/512) 완성 |

### 신규 벤치마크 스크립트

| 파일 | 목적 |
|------|------|
| `bench_spatial_standard_tome.py` | Spatial Standard ToMe vs 4가지 방법 비교 |
| `bench_tuab_four_methods.py` | TUAB 4방법 BS=256/512 측정 |
| `bench_tuev_four_methods.py` | TUEV 4방법 BS=256/512 측정 |
| `bench_comprehensive.py` | 전체 스케줄×방법×BS 종합 벤치마크 |

---

## 3. Spatial Standard ToMe 구현

### 개념

표준 ToMe의 bipartite matching에서 **어떤 쌍을 병합할지** 선택하는 `argsort` 단계에
공간 prior를 반영:

```
기존: edge_idx = node_max.argsort(descending=True)
           → 가장 유사한 쌍부터 병합

신규: combined = node_max - β × spatial_importance_A
     edge_idx = combined.argsort(descending=True)
           → 유사하면서 덜 중요한 토큰부터 병합
```

- merge_wavg (가중 평균 병합) 유지 → 정보 보존
- `apply_patch_spatial_standard(model, beta=0.5)` API 추가

### 추가된 코드 (`labram.py`)

| 함수/클래스 | 역할 |
|------------|------|
| `bipartite_soft_matching_spatial()` | 공간 prior가 결합된 bipartite matching |
| `ToMeSpatialStandardBlock` | 공간 중요도 반영 병합 블록 |
| `apply_patch_spatial_standard()` | 표준 ToMe + 공간 prior 패치 |

### Spatial Standard ToMe vs Spatial Fast ToMe 비교

| | 표준 ToMe | Spatial Standard ToMe | Spatial Fast ToMe |
|-|:---------:|:---------------------:|:-----------------:|
| 토큰 처리 | scatter_reduce (병합) | scatter_reduce (병합) | gather (탈락) |
| 유사도 계산 | k 벡터 코사인 유사도 | k 벡터 + spatial penalty | CLS attention 재활용 |
| 정보 보존 | merge_wavg | merge_wavg | 탈락 (손실) |
| 속도 | 기준보다 느림 | 기준보다 느림 | 기준보다 빠름 |

---

## 4. Spatial Standard ToMe 실험 결과

### TUEV (BS=256)

| 방법 | 스케줄 | 잔여 | Accuracy | Balanced Acc | Cohen κ | F1 | 처리량 | vs기준 |
|------|--------|:---:|:--------:|:------------:|:-------:|:--:|:------:|:------:|
| 기준 | — | 116 | 0.8126 | 0.6597 | 0.6441 | 0.8234 | 4,353 | — |
| **표준 ToMe** | [0×4→4×4→6×4] | 76 | **0.8126** | **0.6603** | 0.6426 | 0.8231 | 4,356 | **×1.00** |
| Spatial 표준 β=0.3 | [0×4→4×4→6×4] | 76 | 0.8096 | 0.6439 | 0.6341 | 0.8204 | 4,321 | ×0.99 |
| Spatial 표준 β=0.5 | [0×4→4×4→6×4] | 76 | 0.8108 | 0.6417 | 0.6357 | 0.8214 | 4,322 | ×0.99 |
| Fast | [0×4→4×4→6×4] | 76 | 0.8069 | 0.6486 | 0.6330 | 0.8183 | 4,762 | ×1.09 |
| **Spatial Fast α=0.5** | **[0×4→4×4→6×4]** | **76** | **0.8153** | 0.6587 | **0.6444** | **0.8252** | 4,731 | ×1.09 |

### TUAB (BS=256)

| 방법 | 스케줄 | 잔여 | PR-AUC | ROC-AUC | Accuracy | Bal.Acc | 처리량 | vs기준 |
|------|--------|:---:|:------:|:-------:|:--------:|:-------:|:------:|:------:|
| 기준 | — | 231 | 0.8266 | 0.8534 | 0.7938 | 0.7899 | 1,934 | — |
| 표준 ToMe | [0×4→4×4→6×4] | 191 | 0.8266 | 0.8533 | 0.7937 | 0.7897 | 1,803 | ×0.93 |
| Spatial 표준 β=0.3 | [0×4→4×4→6×4] | 191 | 0.8261 | 0.8544 | 0.7933 | 0.7893 | 1,800 | ×0.93 |
| **Spatial 표준 β=0.3** | **[0×2→4×6→6×4]** | **183** | **0.8278** | **0.8563** | **0.7941** | **0.7897** | 1,794 | ×0.93 |
| **Fast** | [0×2→4×6→6×4] | 183 | 0.8303 | 0.8550 | 0.7966 | 0.7924 | **2,070 ×1.07** | — |

### 결론: 왜 Spatial이 병합(merge) 방식에서 역효과인가

```
표준 ToMe의 bipartite matching:
  "가장 유사한 쌍 → 병합" → 이미 정보 손실 최소화된 최적 매칭

Spatial prior 추가 시:
  "덜 중요한 토큰을 먼저 병합" → 최적 매칭에서 강제로 벗어남 → 정보 손실 증가

→ Spatial prior는 탈락(prune, Fast ToMe) 방식에서만 효과적
   병합(merge, Standard ToMe) 방식에서는 역효과
```

---

## 5. 종합 벤치마크 결과 (4 방법 × 전체 스케줄 × BS)

### 스케줄 및 방법

- **방법**: 기준, Fast, Spectral α=0.3, Spatial α=0.3
- **TUEV 스케줄**: [0×4→4×4→6×4], [4×12], [6×12], [8×12]
- **TUAB 스케줄**: [0×2→8×10], [4×12], [6×12], [8×12]
- **배치 크기**: 128, 256 (512는 TUAB 메모리 부족, TUEV 기준값 비정상)

### TUEV 핵심 결과 (BS=256)

| 방법 | 스케줄 | 잔여 | Accuracy | Bal.Acc | 처리량 | vs기준 |
|------|--------|:---:|:--------:|:-------:|:------:|:------:|
| **Spatial α=0.3** | **[6×12]** | **44** | **0.8182** | 0.6337 | **5,918** | **×1.36** |
| Spectral α=0.3 | [4×12] | 68 | 0.7992 | **0.6495** | 5,123 | ×1.18 |
| Fast | [8×12] | 20 | 0.7958 | 0.5204 | 6,889 | ×1.58 |
| Spatial α=0.3 | [0×4→4×4→6×4] | 76 | 0.8140 | 0.6596 | 4,730 | ×1.09 |

> **[6×12] Spatial α=0.3**: 기준 대비 Accuracy +0.0056, 처리량 ×1.36 — TUEV 전체 최고 균형점

### TUAB 핵심 결과 (BS=256)

| 방법 | 스케줄 | 잔여 | PR-AUC | ROC-AUC | Accuracy | 처리량 | vs기준 |
|------|--------|:---:|:------:|:-------:|:--------:|:------:|:------:|
| **Spatial α=0.3** | **[8×12]** | **135** | **0.8363** | **0.8589** | **0.7947** | 2,266 | ×1.17 |
| Spatial α=0.3 | [6×12] | 159 | 0.8298 | 0.8566 | 0.7928 | 2,266 | ×1.17 |
| Fast | [0×2→8×10] | 151 | 0.8303 | 0.8543 | 0.7981 | 2,247 | ×1.16 |
| Fast | [8×12] | 135 | 0.8284 | 0.8520 | 0.7969 | **2,429** | **×1.25** |

> **[8×12] Spatial α=0.3**: 기준 대비 PR-AUC +0.0097, ROC-AUC +0.0055 — TUAB 전체 최고 지표

---

## 6. experimental_results.md 최종 구성

```
experimental_results.md (완성)
├── 실험 개요 (방법 요약, 스케줄 표기법)
├── TUEV
│   ├── BS=128 전체 수치표 (13행)
│   ├── BS=256 전체 수치표 (13행)
│   ├── BS=512 수치표 (13행, vs기준만 참고)
│   └── TUEV 소결
└── TUAB
    ├── BS=128 전체 수치표 (13행)
    ├── BS=256 전체 수치표 (13행)
    ├── BS=512 수치표 (13행, ⚠️ 처리량 비정상 주석)
    └── TUAB 소결
└── 종합 비교표 (TUEV·TUAB 목적별 최고 설정)
```

---

## 7. 전체 방법 계층 정리

```
labram.py (1,100+ 줄, 45개 함수/클래스)
│
├── 표준 ToMe
│   ├── ToMeAttention          k.mean(heads) → metric
│   ├── ToMeBlock              bipartite matching + merge_wavg
│   └── apply_patch()
│
├── Fast ToMe
│   ├── FastToMeAttention      attn 반환 → metric 재활용
│   ├── FastToMeBlock          CLS attention + topk + gather
│   └── apply_patch_fast()
│
├── Spectral Fast ToMe
│   ├── (FastToMeAttention 재사용)
│   ├── SpectralFastToMeBlock  CLS + 밴드파워 중요도 결합
│   └── apply_patch_spectral_fast(alpha)
│
├── Spatial Fast ToMe                           ← 최고 성능 방법
│   ├── (FastToMeAttention 재사용)
│   ├── SpatialFastToMeBlock   CLS + 전극 공간 고립도 결합
│   └── apply_patch_spatial_fast(alpha)
│
├── Adaptive Fast ToMe
│   ├── (FastToMeAttention 재사용)
│   ├── AdaptiveFastToMeBlock  배치 entropy → r 동적 결정
│   └── apply_patch_adaptive_fast(r_schedule, thresholds)
│
└── Spatial Standard ToMe                       ← 신규 (오늘 추가)
    ├── bipartite_soft_matching_spatial()        standard matching + spatial penalty
    ├── ToMeSpatialStandardBlock                 공간 prior 반영 병합
    └── apply_patch_spatial_standard(beta)
```

---

## 8. 최종 권장 설정

### TUEV

| 목표 | 방법 | 스케줄 | Accuracy | Bal.Acc | 처리량 |
|------|------|--------|:--------:|:-------:|:------:|
| 정확도+속도 균형 | **Spatial Fast α=0.3** | **[6×12]** | **0.8182** | 0.6337 | ×1.36 |
| Balanced Acc 유지 | Spectral Fast α=0.3 | [4×12] | 0.7992 | **0.6495** | ×1.18 |
| 속도 극대화 | Fast | [8×12] | 0.7958 | 0.5204 | ×1.58 |
| 보수적 (정확도 보존) | Spatial Fast α=0.3 | [0×4→4×4→6×4] | 0.8140 | 0.6596 | ×1.09 |

### TUAB

| 목표 | 방법 | 스케줄 | PR-AUC | ROC-AUC | 처리량 |
|------|------|--------|:------:|:-------:|:------:|
| ROC-AUC / PR-AUC 최대 | **Spatial Fast α=0.3** | **[8×12]** | **0.8363** | **0.8589** | ×1.17 |
| Accuracy 최대 | Fast | [0×2→8×10] | 0.8303 | 0.8543 | ×1.16 |
| 속도 최대 | Fast | [8×12] | 0.8284 | 0.8520 | ×1.25 |
| 보수적 (정확도 보존) | Fast | [4×12] | 0.8294 | 0.8543 | ×1.10 |
