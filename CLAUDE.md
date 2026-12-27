# CLAUDE.md

## 이 저장소
SymPy로 정답이 확실한 다항식 미분·부정적분·정적분 문제를 만들고, T5를 파인튜닝해 직접 풀게 하는 Python CLI 프로젝트입니다. 화면·서버·배포 설정은 없습니다. 사용 설명은 `README.md`(한국어)에 있고, 코드 주석·출력·문서·커밋 메시지는 한국어로 씁니다. GitHub 저장소는 **공개** 상태입니다.

## 구조와 의존 방향
| 경로 | 역할 |
|---|---|
| `src/problems.py` | 핵심: 문제 생성, 문자열 형식, 풀이 과정, 자릿수 쪼개기, 채점, LaTeX 변환 (sympy와 표준 라이브러리만 사용) |
| `src/make_dataset.py` | 진입점: `data/*.jsonl`, `data/ood/*.jsonl`, 문제지(`.md`, `.tex`) 생성 |
| `src/train.py` | 진입점: T5 파인튜닝, 정답률 평가, `format.json`·`accuracy.json`·`samples.md` 저장 |
| `src/solve.py` | 진입점: 학습된 모델에게 새 문제를 내는 대화형 CLI |
| `docs/sample_problem_sheet.{md,tex}` | `make_dataset.py`가 만든 예시 문제지 |
| `notebooks/original_colab_notebook.ipynb` | 처음 버전 Colab 노트북 (기록용) |

의존 방향은 진입점 3개 → `problems.py` 한 방향입니다. 진입점끼리는 import하지 않고, `problems.py`는 진입점이나 torch·transformers·datasets를 import하지 않습니다. 무거운 라이브러리는 진입점 함수 안에서 지연 import합니다. `src/`는 패키지가 아니며 `python src/<파일>.py`로 실행해 `from problems import ...`가 동작합니다.

## 명령 (저장소 루트에서)

### 실행해 확인함 (2026-12-27, macOS arm64, Python 3.12.13, sympy 1.14.0, transformers 5.27.1, datasets 5.2.0, torch 2.16.0)
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python 'accelerate>=1.1.0'   # requirements.txt에 빠져 있음
.venv/bin/python -m compileall -q src                          # 문법 검사
.venv/bin/python src/make_dataset.py                           # data/ 생성 (기본값, 약 40초)
.venv/bin/python src/make_dataset.py --count 1000 --out-dir "$(mktemp -d)"   # 문제지가 docs/ 예시와 바이트 단위로 같음
.venv/bin/python src/train.py --help
.venv/bin/python src/solve.py --help
```

### 실행하지 못함
- `python src/train.py`: 모델 다운로드와 학습이 필요합니다(GPU 권장). 실제 t5-small 토크나이저 동작과 정답률은 확인되지 않았습니다.
- `python src/solve.py --model-dir model/fine_tuned_model`: 학습된 모델이 저장소에 없습니다.

### 테스트·린트
**없습니다.** 테스트 코드, 린터·포매터·타입 검사 설정, git 훅, CI 워크플로가 하나도 없습니다.

## 도메인 규칙
- 문제 문자열 형식(`derivative:`, `integrate:`, `definite integral: <식> from a to b`)은 데이터 생성·학습·풀이가 공유하는 계약입니다. `problems.py`에서만 정의하고 바꿉니다.
- 모델 입출력은 ASCII, 사람에게 보여 줄 때만 LaTeX입니다. T5 토크나이저에 `\ { }`가 없다는 것이 이유입니다(코드 주석 기준).
- 부정적분 정답은 ` + C`로 끝납니다. 풀이 과정의 마지막은 항상 `answer: <정답>`이고 채점은 그 뒤만 봅니다.
- 범위: 학습은 계수 절댓값 1~20·차수 0~10, `ood_coef`는 계수 21~50, `ood_degree`는 차수 11~15 항을 반드시 포함. 항은 1~3개, 정적분 구간은 `a∈[-3,2]`, `b∈[a+1,3]`.
- `data/ood/`는 학습에 절대 넣지 않습니다. 검증 분할은 `data/*.jsonl`의 10%입니다.
- 학습 형식(풀이 과정, 자릿수 쪼개기, 정답 최대 길이)은 `train.py`가 `format.json`에 쓰고 `solve.py`가 읽습니다. 둘은 함께 바꿉니다.
- 자릿수 쪼개기는 "숫자 공백 숫자"를 다시 붙입니다. 형식에 띄어 쓴 두 숫자를 새로 넣으면 복원이 깨집니다.
- 같은 `--seed`면 같은 데이터가 나와야 합니다(난수는 `new_rng`로 전달).

## 건드리면 안 되는 것
- `notebooks/`: 처음 버전의 기록입니다. 개선 코드를 옮겨 넣지 않습니다(메타데이터 정리는 소유자 확인 후 별도 작업).
- `docs/sample_problem_sheet.*`: 손으로 고치지 않습니다. 형식이 바뀌면 `--count 1000`으로 다시 만들어 복사합니다.
- `data/`, `model/`, `results/`, 모델 가중치, `.env`: 커밋하지 않습니다.
- 학습, 모델 다운로드, 유료 API 호출은 사용자가 요청할 때만 합니다.

## 알려진 문제
1. **일반화 정답률이 정적분만 채점**: `train.py`의 `load_ood`가 파일 이름순으로 이어 붙이고 앞 500개(`--eval-samples`)만 씁니다. 기본 데이터에서 `ood_coef`, `ood_degree` 모두 500개 전부 정적분임을 확인했습니다. 검증 세트(세 유형 혼합)와 비교할 수 없습니다.
2. **채점기가 모델 출력을 실행**: `is_correct`·`answer_to_latex`의 `sympify`는 내부에서 `eval`을 씁니다. 코드 문자열이 실행되고, `9**9**9`는 10초 안에 끝나지 않았습니다. 남이 준 모델을 `--model-dir`로 열지 마세요.
3. **채점이 느슨함**: `+ C` 누락·불필요한 `+ C`·계산하지 않은 `integrate(...)`가 정답 처리되고, `+C`(공백 없음)는 오답이 됩니다.
4. `requirements.txt`에 `accelerate`가 없어 README 설치만으로는 `Seq2SeqTrainingArguments`에서 `ImportError`가 납니다. 버전 상한도 없습니다.
5. 모델 폴더가 없으면 `solve.py`가 Hugging Face 저장소 이름으로 해석해 접속 오류를 냅니다.
6. 평가는 `num_beams=1`, `solve.py`는 4라서 정답률과 시연 결과가 다를 수 있습니다. 토큰 길이 검사는 학습 문제 200개만 보고 정답 제한과만 비교합니다.
7. 중복: `NAMES`(`problems.py`, `solve.py`), 풀이 계산 두 벌(`solution_steps`, `steps_to_latex`), 정적분 `F(b)-F(a)` 계산 세 곳(`make_problem`, `solution_steps`, `steps_to_latex`), JSONL 쓰기 두 곳(`make_dataset.py`의 `main`).
8. 학습 결과(정답률, 로그, 예시)가 저장소에 없습니다. 노트북은 셀 8개 중 2개만 실행 기록이 있습니다.

## 작업 규칙

1. 구현, 개선, 수정 등 작업 진행은 로컬과 원격에 브랜치/워크트리(반드시 프로젝트 폴더 `.worktrees` 밑에 만들 것) 개설 후 진행.
2. 모든 코드는 '클린아키텍처'와 'SOLID' 원칙을 절대 준수할 것. (아키텍처는 일류적 구성이어야 함.)
3. 설계상 필요한(타당한) 경우를 제외하고 중복구현을 절대 금지함.
4. advisor 및 code-review를 적극 활용해 2번 원칙과 코드 품질을 유지할 것. 리뷰는 변경 전체를 한 번에 하고, 지적 사항을 모두 고친 뒤 고친 부분만 다시 확인할 것. (600줄이 넘어가는 파일은 미준수 의심해볼 것.)
5. 작업 범위를 축소하거나 미루지 말 것. 발견한 결함은 모두 근본 수정. 새 기능은 추가하지 말고 보고.
6. 규칙은 메모리가 아닌 구조(테스트·훅·검사)로 강제할 것.
7. 해당 브랜치를 각 단계별로 커밋(커밋은 항상 원격도 함께)/푸시. (원격 레포가 없는 경우 private 레포 생성)
8. 끝나면, 전체 CI를 통과시킨 뒤 PR로 묶어 메인으로 머지 후 배포·검증. (배포 설정이 되어 있지 않으면 무시) 테스트 합격 여부를 시간·속도나 재실행에 기대지 말 것.
9. 마무리로 해당 브랜치와 워크트리를 로컬·원격 모두 제거(로컬 브랜치 폴더 포함). graphify 지식그래프 갱신.
10. 작업은 의존관계를 파악해 워크플로우 및 다중 에이전트를 활용할 것. (의미없는 대기 시간 최소화)
11. 스킬을 적절하게 활용할 것. (필수: graphify[`graphify-out`은 `.gitignore`에 추가] / 선택: hallmark, Impeccable, unslop, cloudflare/security-audit-skill)
12. 깃허브 CI 사용 금지. (배포를 위한 Caddy 정도만 허용)
13. Paseo Advisor(/paseo-advisor, [Advisor])는 사용자가 별도로 지정하지 않으면 Advisor(Claude)를 우선 사용한다. Claude 사용 불가·한도 초과·서비스 오류일 때만 동일한 요청으로 Advisor Fallback(GPT)을 한 번 호출하고 전환 사실을 알린다. 거절·취소·권한 대기 시에는 전환하지 않는다.

## 이 프로젝트에 적용할 때
- **1·7·9**: 워크트리는 `.worktrees/<이름>`, 기본 브랜치는 `main`, 원격은 `origin`(이미 있음).
- **2**: 안쪽 계층은 `src/problems.py`, 바깥 계층(입출력·프레임워크)은 `make_dataset.py`·`train.py`·`solve.py`. 지금 `problems.py`는 생성·채점·LaTeX 표기를 한 파일에 담고 있어, 손댈 때 책임 분리를 먼저 검토합니다.
- **3**: 문제 형식·범위·유형 이름은 `problems.py`의 것을 import합니다(남은 중복은 알려진 문제 7).
- **4**: 600줄이 넘는 파일은 없습니다(최대 `problems.py` 약 250줄).
- **5**: 삼각·지수·로그 함수 같은 문제 범위 확장은 새 기능이므로 보고만 합니다.
- **6**: 아직 강제 장치가 없습니다. 필요한 것: 모델 없이 도는 `tests/`(일반화 평가의 유형 구성, 채점기 안전성과 `+ C`, 형식 왕복 변환, 의존 방향), 이를 돌리는 `.githooks/pre-push`(`git config core.hooksPath .githooks`), 600줄 검사.
- **8**: "전체 CI"는 로컬에서 `compileall` → `make_dataset.py --count 200 --ood-count 50 --out-dir <임시 폴더>` → `train.py --help` → `solve.py --help`, 테스트가 생기면 테스트까지입니다. 배포 설정이 없어 배포 단계는 해당 없습니다. 데이터 생성 소요 시간은 합격 기준이 아닙니다.
- **10**: `problems.py` 변경은 세 진입점에 영향을 주므로 먼저 끝내고, 진입점별 작업만 병렬로 나눕니다.
- **11**: graphify는 `graphify extract . --code-only`(API 키 불필요, 노트북은 제외됨)로 만들고 이후 `graphify update .`. 화면이 없어 hallmark·Impeccable·unslop은 해당 없습니다. 모델 출력 채점·모델 로딩을 바꿀 때는 `cloudflare/security-audit-skill`이 맞습니다.
- **12**: `.github/`와 워크플로가 없습니다. 추가하지 말고 로컬 훅으로 검사합니다.
