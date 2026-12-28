# 장애 사례 수에 따른 서비스 단위 이상 탐지 성능의 변화

마이크로서비스 메트릭으로 한 개인 실험이다.
[RCAEval](https://doi.org/10.5281/zenodo.14590730) 데이터를 사용하며 RCAEval 공식 프로젝트가 아니다.

- 설계와 전체 결과: [plans/experiment_design.md](plans/experiment_design.md)
- 발표 자료: [docs/presentation.html](docs/presentation.html) (브라우저로 열고 ← → 키로 넘긴다)

## 질문

정상 데이터는 많고 장애 사례는 드물다. 장애 이력이 쌓이면 지도 학습은 얼마나 나아지는가?
정상만 아는 모델(z-score, Isolation Forest)과 장애를 배운 모델(Random Forest, XGBoost)을 비교했다.

## 결과 요약

RE1으로 학습·평가하고, 같은 모델과 임계값을 RE2에 한 번 적용해 확인했다.

| RE1에서 관찰 | RE2에서 |
|---|---|
| 장애를 배운 모델이 전체적으로 더 적게 놓친다 | 확인 (DISK 장애는 예외) |
| 장애 사례를 늘려도 더 빨리 알려주지 않는다 | 확인 |
| 장애 사례가 쌓이면 놓침이 줄어든다 | **확인되지 않음** |

10회 평균. 지연은 탐지한 케이스의 중앙값이다.

| 모델 (학습 장애 사례) | RE1 사전 경보 | RE1 놓침 | RE1 지연 | RE2 사전 경보 | RE2 놓침 | RE2 지연 |
|---|---|---|---|---|---|---|
| z-score (0) | 8.0% | 14.7% | 80초 | 7.0% | 11.5% | 80초 |
| Isolation Forest (0) | 14.1% | 32.8% | 30초 | 15.0% | 17.5% | 35초 |
| Random Forest (15) | 5.5% | 9.7% | 64초 | 17.9% | 5.0% | 40초 |
| Random Forest (300) | 10.1% | 6.7% | 80초 | 9.3% | 5.5% | 77초 |
| XGBoost (15) | 9.3% | 11.5% | 80초 | 14.7% | 6.5% | 84초 |
| XGBoost (300) | 8.7% | 6.7% | 85초 | 13.2% | 6.6% | 85초 |

모델별 평가(RE1·RE2, D=120초 기준):

- **z-score:** 학습 없이 쓰는 기준선. 사전 경보는 낮지만 놓침이 지도 모델보다 많고, 지연은 80초다.
- **Isolation Forest:** 가장 빨리 알리지만(30~35초) 가장 많이 놓친다. 특히 RE2에서 DELAY 장애를 절반 이상 놓쳤다.
- **Random Forest:** 놓침이 가장 적은 편이고 XGBoost보다 빠르다. 다만 사례를 늘릴수록 지연이 길어졌다.
- **XGBoost:** 놓침은 Random Forest와 비슷하거나 많고 지연이 80초 이상으로 길다. DISK 장애에 약했다.

함께 봐야 할 점:

- **메트릭만 사용했다.** RCAEval의 RE2에는 로그와 트레이스도 있지만 쓰지 않았다. 결과는 메트릭 기반 탐지에만 해당한다.
- 학습 데이터에서 사전 경보 10% 이하로 맞춘 임계값이 RE2에서는 최대 19%였다. TT에서 특히 높았다.
- 학습에 없던 SOCKET 장애는 지도 모델이 다른 유형보다 많이 놓쳤다.
- 라벨 제외 시간 D=120초는 검증 구간에서 정했다. RE1 테스트에서는 D=0초의 수치가 더 좋았다.
- 주입한 장애와 벤치마크 데이터에 대한 결과다. 실제 운영 환경의 성능이 아니다.

## 방법

| 항목 | 내용 |
|---|---|
| 데이터 | RE1 375케이스(학습 300, 테스트 75), RE2 270케이스. Online Boutique, Sock Shop, Train Ticket의 메트릭 |
| 정규화 | 케이스의 처음 120초 기준 z값, ±20에서 자름 |
| 윈도우 | 서비스별 60초, 5초 간격 |
| 피처 | CPU·메모리·지연·에러·워크로드 × 평균·최대·최소·표준편차·기울기 = 25개 |
| 경보 | 점수가 임계값을 3회 연속 넘음 |
| 판정 | 사전 경보(주입 직전 120초) → 탐지(주입한 서비스에 경보) → 놓침 |

## 실행

Python 3.12와 [uv](https://docs.astral.sh/uv/)가 필요하다. 모든 명령은 저장소 루트에서 실행한다.

```bash
uv sync
uv run pytest
uv run ruff check .
```

### 데이터

[Zenodo 14590730](https://zenodo.org/records/14590730)에서 받아 `data/`에 푼다(저장소에는 올리지 않는다).

```
data/re1-ob/RE1-OB/<서비스>_<장애>/<반복>/   # re1-ss, re1-tt도 같은 구조
data/re2-ob/RE2-OB/<서비스>_<장애>/<반복>/   # re2-ss, re2-tt도 같은 구조
```

RE2는 압축 파일이 4.2GB지만 필요한 것은 `simple_metrics.csv`와 `inject_time.txt`뿐이다.

```bash
unzip data/re2-ob/RE2-OB.zip '*/simple_metrics.csv' '*/inject_time.txt' -d data/re2-ob
```

### 실험

`run_*`은 결과를 `results/`에 이어 쓰고, 끝난 조합은 건너뛴다. 저장소에는 결과 CSV가 들어 있으므로,
처음부터 다시 돌리려면 해당 `results/*_cases.csv`를 먼저 지운다. 긴 실행은 몇 시간 걸릴 수 있다.

| 순서 | 명령 (`uv run python -m ...`) | 내용 |
|---|---|---|
| 1 | `scripts.build_features` | 피처 테이블 생성 |
| 2 | `scripts.run_validation` | 검증 구간 점검 |
| 3 | `scripts.select_delay` | D 결정 |
| 4 | `scripts.run_main` → `scripts.report_main` | 주 실험 |
| 5 | `scripts.report_threshold` | 보조 분석 C: 임계값 정확도 |
| 6 | `scripts.run_aux_a` → `scripts.report_aux_a` | 보조 분석 A: D 민감도 |
| 7 | `scripts.run_aux_b` → `scripts.report_aux_b` | 보조 분석 B: 임계값 허용치 |
| 8 | `scripts.run_aux_d` → `scripts.report_aux_d` | 보조 분석 D: 처음 보는 서비스 |
| 9 | `scripts.run_re2` → `scripts.report_re2` | RE2 확인 평가 |

`scripts.measure_latency`와 `results/time_split*.csv`, `results/latency.csv`는 이전 설계의 것이며 현재 결과와 무관하다.

## 구조

```
src/dataset/      케이스 읽기, 정규화, 윈도우 피처
src/models/       탐지 모델 4종
src/evaluation/   분할, 임계값, 경보와 판정
src/scripts/      실험 실행과 요약
tests/            단위 테스트
results/          결과 CSV와 그래프
plans/            실험 설계와 결과 기록
docs/             발표 자료
```

## 참고 문헌

Pham, Zhang, Ha, Salim, Zhang. *RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems with
Telemetry Data.* WWW Companion 2025. [doi:10.1145/3701716.3715290](https://doi.org/10.1145/3701716.3715290)
