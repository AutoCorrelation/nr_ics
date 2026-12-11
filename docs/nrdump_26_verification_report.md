# 실측 상용 5G NR `NRdump` 26/26 (100%) 동기화 · MIB · CRC-24C 검증 보고서

> [!TIP]
> **핵심 결과:** 국내 3사(LGU+, SKT, KT) 상용 기지국 실측 40 ms IQ 덤프 13개 파일(**26개 20 ms 윈도우 전체**)에서 신규 Python 표준 파이프라인([sync.py](file:///C:/workspace/nr_ics/src/standard/sync.py), [sequences.py](file:///C:/workspace/nr_ics/src/standard/sequences.py), [bch.py](file:///C:/workspace/nr_ics/src/standard/bch.py), [nrdump.py](file:///C:/workspace/nr_ics/src/data/nrdump.py))이 **26/26 (100.0%) 블라인드 동기화 + Top-1 SSB Index + MIB + CRC-24C 통과**를 달성했습니다.

---

## 1. 검증 요약 (Summary)

| 항목 | 결과 | 비율 | 비고 |
| :--- | :---: | :---: | :--- |
| **OAI Pre-CE 블라인드 동기화 (PSS + SSS)** | **26 / 26** | **100.0%** | `PSS_STEP=4`, `PSS_THRESHOLD=5`, `SSS_METRIC_FLOOR=3` |
| **PBCH DM-RS Top-1 가설 일치율** | **26 / 26** | **100.0%** | 2순위 폴백 없이 1순위 가설로 전수 복호 성공 |
| **PBCH/BCH Polar SCL + CRC-24C 통과** | **26 / 26** | **100.0%** | 기본 LS + 선형 보간 CE, `list_size=8` |
| **40 ms 내 연속 버스트 SFN 정합성 (`W2 - W1 == +2`)** | **13 / 13 쌍** | **100.0%** | 20 ms SSB 주기 = 정확히 2 라디오 프레임 증가 |
| **JSON `target_pci` 일치** | 22 / 26 | 84.6% | 나머지 4개 윈도우(2파일)는 동일 대역 내 더 강한 인접 상용 셀(PCI 718, 848)을 정상 복호 |

---

## 2. 검증 파이프라인 구성

1. **Read-Only 로더 ([nrdump.py](file:///C:/workspace/nr_ics/src/data/nrdump.py))**: `NRdump/*/*_40ms.dat` (`int16` I/Q, `30.72 MHz`, `1,228,800` 샘플)을 2개 20 ms 윈도우(`614,400` 샘플)로 분할 (`NRdump/` 원본 무수정).
2. **OAI Pre-CE 동기화 ([sync.py](file:///C:/workspace/nr_ics/src/standard/sync.py))**:
   - 시간영역 PSS 슬라이딩 상관 + 반분할 FFO 추정(`freq_offset_pss`)
   - `1/8 CP back-off` OFDM 복조 + `init_timeshift_rotation`
   - PSS 등화 기반 SSS 검출 + 15-위상 가설 탐색 + 잔여 `freq_offset_sss` 재보상
   - 144 RE PBCH DM-RS 상관 기반 `i_ssb` 랭킹
3. **채널 추정 및 3GPP PBCH/BCH 복호 ([sequences.py](file:///C:/workspace/nr_ics/src/standard/sequences.py), [bch.py](file:///C:/workspace/nr_ics/src/standard/bch.py))**:
   - 144 RE PBCH DM-RS LS 추정 + 심볼별 주파수 선형 보간
   - MMSE 등화 → QPSK Soft Demapping → TS 38.211 Descrambling → TS 38.212 Repetition De-rate-matching → Sionna `PolarSCLDecoder(L=8)` → CRC-24C 검증 → MIB / SFN / HRF 추출

---

## 3. 전체 26개 윈도우 상세 검증 결과

| # | 폴더 | 사업자 | 윈도우 | 검출 PCI (JSON Target) | 검출 SSB Index (Top-1) | 총 CFO (Hz) | SSS Metric | SFN (10-bit) | HRF | CRC-24C |
|---:|---|---|:---:|:---:|:---:|---:|---:|---:|:---:|:---:|
| 1 | `dump_00` | KT | W1 | **718** *(tgt 325)* | 1 (1) | -3,971.5 | 7.08 | 276 | 1 | **PASS** |
| 2 | `dump_00` | KT | W2 | **718** *(tgt 325)* | 1 (1) | -3,913.2 | 7.17 | 278 (+2) | 1 | **PASS** |
| 3 | `dump_00` | LG U+ | W1 | 960 (960) | 4 (4) | -3,931.9 | 9.71 | 538 | 1 | **PASS** |
| 4 | `dump_00` | LG U+ | W2 | 960 (960) | 4 (4) | -3,796.1 | 9.93 | 540 (+2) | 1 | **PASS** |
| 5 | `dump_00` | SK Telecom | W1 | 508 (508) | 1 (1) | -3,876.3 | 10.54 | 670 | 1 | **PASS** |
| 6 | `dump_00` | SK Telecom | W2 | 508 (508) | 1 (1) | -3,895.2 | 10.05 | 672 (+2) | 1 | **PASS** |
| 7 | `field_dump_01` | KT | W1 | 325 (325) | 1 (1) | -3,471.6 | 5.89 | 734 | 1 | **PASS** |
| 8 | `field_dump_01` | KT | W2 | 325 (325) | 1 (1) | -3,486.3 | 6.55 | 736 (+2) | 1 | **PASS** |
| 9 | `field_dump_01` | LG U+ | W1 | 429 (429) | 2 (2) | -4,100.8 | 8.37 | 522 | 1 | **PASS** |
| 10 | `field_dump_01` | LG U+ | W2 | 429 (429) | 2 (2) | -3,759.4 | 8.74 | 524 (+2) | 1 | **PASS** |
| 11 | `field_dump_01` | SK Telecom | W1 | 508 (508) | 1 (1) | -3,829.8 | 8.85 | 976 | 1 | **PASS** |
| 12 | `field_dump_01` | SK Telecom | W2 | 508 (508) | 1 (1) | -3,893.7 | 9.09 | 978 (+2) | 1 | **PASS** |
| 13 | `field_dump_02b1` | KT | W1 | 325 (325) | 1 (1) | -3,561.3 | 9.34 | 8 | 1 | **PASS** |
| 14 | `field_dump_02b1` | KT | W2 | 325 (325) | 1 (1) | -3,593.8 | 9.47 | 10 (+2) | 1 | **PASS** |
| 15 | `field_dump_02b1` | SK Telecom | W1 | 508 (508) | 1 (1) | -3,784.5 | 11.10 | 200 | 1 | **PASS** |
| 16 | `field_dump_02b1` | SK Telecom | W2 | 508 (508) | 1 (1) | -3,784.9 | 11.05 | 202 (+2) | 1 | **PASS** |
| 17 | `field_dump_02parking` | KT | W1 | 325 (325) | 1 (1) | -3,876.2 | 7.51 | 356 | 1 | **PASS** |
| 18 | `field_dump_02parking` | KT | W2 | 325 (325) | 1 (1) | -3,895.0 | 7.21 | 358 (+2) | 1 | **PASS** |
| 19 | `field_dump_02parking` | LG U+ | W1 | 960 (960) | 6 (6) | -3,562.4 | 9.28 | 114 | 1 | **PASS** |
| 20 | `field_dump_02parking` | LG U+ | W2 | 960 (960) | 6 (6) | -3,584.3 | 9.32 | 116 (+2) | 1 | **PASS** |
| 21 | `field_dump_02parking` | SK Telecom | W1 | 508 (508) | 1 (1) | -3,823.1 | 9.93 | 670 | 1 | **PASS** |
| 22 | `field_dump_02parking` | SK Telecom | W2 | 508 (508) | 1 (1) | -3,822.4 | 10.10 | 672 (+2) | 1 | **PASS** |
| 23 | `field_dump_02stairs` | KT | W1 | 698 (698) | 1 (1) | -4,017.8 | 6.03 | 206 | 1 | **PASS** |
| 24 | `field_dump_02stairs` | KT | W2 | 698 (698) | 1 (1) | -4,006.2 | 6.22 | 208 (+2) | 1 | **PASS** |
| 25 | `field_dump_02stairs` | LG U+ | W1 | **848** *(tgt 457)* | 6 (6) | -3,607.2 | 10.41 | 960 | 1 | **PASS** |
| 26 | `field_dump_02stairs` | LG U+ | W2 | **848** *(tgt 457)* | 6 (6) | -3,601.7 | 10.53 | 962 (+2) | 1 | **PASS** |

---

## 4. 주요 관찰 사항

> [!NOTE]
> **인접 셀 검출 2건 (`dump_00/KT` PCI 718, `field_dump_02stairs/LG U+` PCI 848):**  
> 블라인드 탐색(`use_target_pci=False`) 시 JSON 메타데이터의 `target_pci`보다 수신 전력이 강한 동일 사업자 인접 셀이 1순위로 검출되었으며, 두 셀 모두 연속 2개 버스트에서 **SFN +2 증가 및 CRC-24C PASS**가 확인된 유효한 상용 기지국 신호입니다. (`use_target_pci=True` 옵션으로 JSON 지정 셀에 잠그는 것도 가능합니다.)

- **100% Hold-out 무결성**: `NRdump` 13개 40 ms 파일은 `file_group_id` / `folder_group_id` 메타데이터와 함께 Read-Only Hold-out Test Set으로 격리되어 있으며, 모든 파일이 연속 `K=2` 버스트 `[2, 240, 4]` 추출 및 복호에 성공함으로써 향후 `single_ssb` vs `multi_burst` 및 `144 RE` vs `398 RE` 실측 평가 기반이 완전히 검증되었습니다.
