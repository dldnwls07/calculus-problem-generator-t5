# 미분·적분 문제 생성 및 풀이 AI (T5 파인튜닝)

SymPy로 정답이 확실한 미분·적분 문제를 자동으로 만들고, 그 문제로 T5 언어 모델을 파인튜닝해 직접 풀게 해 보는 프로젝트입니다.
고등학교 수학(미적분) 세특 탐구로 진행했습니다.

## 쓴 기술

- Python
- SymPy: 다항식 미분·적분을 계산해 정답이 있는 문제 데이터 생성, 안전한 수식 검증 및 채점
- Hugging Face Transformers, Accelerate, Datasets: T5 모델 파인튜닝 (`Seq2SeqTrainer`)
- Pytest: 오프라인 단위·스모크·구조 가드 테스트
- Google Colab (GPU 학습)

## 구성

| 파일 | 하는 일 |
|---|---|
| `src/safe_expr.py` | Python `ast` 기반의 안전한 다항식 수식 파서 및 `+ C` 조건 비교기(외부 ML 의존성 없음) |
| `src/problems.py` | 문제 만들기, 항별 풀이 과정 만들기, 숫자 자릿수 쪼개기, 적분상수 규칙 채점, LaTeX 변환을 모은 공통 모듈 |
| `src/make_dataset.py` | 미분·부정적분·정적분 문제를 유형별로 정확히 N개(기본 1만 개)씩 중복 없이 만들어 `data/*.jsonl`로 저장하고, 학습 때 안 쓰는 범위의 일반화 시험 문제(`data/ood/`)와 풀이가 달린 LaTeX 문제지(`problem_sheet.md`, `problem_sheet.tex`)도 만듦 |
| `src/train.py` | 90%로 T5를 파인튜닝하고, 나머지 10%와 일반화 시험 문제를 세 유형이 고르게 섞이도록 뽑아 정답률·유형별 개수(`accuracy.json`)와 예시 표(`samples.md`, LaTeX)를 저장 |
| `src/solve.py` | 로컬 모델 폴더(`--model-dir`)를 검증한 뒤 새 문제를 내고, 모델 풀이·답과 정답 풀이를 LaTeX로 보여 주며 맞았는지 표시 (Colab에서는 수식으로 렌더링, `--dist`로 처음 보는 범위의 문제도 낼 수 있음) |
| `tests/` | 모델 다운로드 없이 도는 오프라인 `pytest` 테스트 스위트(채점 안전성, 일반화 평가 균형, CLI 검증, 저장소 가드) |
| `.githooks/pre-push` | `.github/workflows/` 없음, `compileall`, `pytest`, 노트북 메타데이터 0건을 확인하는 로컬 훅 |
| `requirements-dev.txt` | 실행 의존성(`requirements.txt`)과 테스트 도구(`pytest`) 목록 |
| `notebooks/original_colab_notebook.ipynb` | 2년 전 처음 버전 코드 (기록용) |

문제 예시 (사람이 보는 LaTeX):

| 문제 | 정답 |
|---|---|
| $\frac{d}{dx} \left(- 12 x^{4} - 5 x - 6\right)$ | $- 48 x^{3} - 5$ |
| $\int \left(5 x^{4} - 18\right)\,dx$ | $x^{5} - 18 x + C$ |
| $\int_{0}^{3} \left(- 14 x^{6}\right)\,dx$ | $-4374$ |

모델이 실제로 읽고 쓰는 형식은 아래처럼 ASCII입니다. T5 토크나이저에는 `\`, `{`, `}` 같은 LaTeX 문자가 없어서, 학습은 이 형식으로 하고 사람에게 보여 줄 때만 LaTeX로 바꿉니다.

```
derivative: -12*x**4 - 5*x - 6   →  -48*x**3 - 5
integrate: 5*x**4 - 18           →  x**5 - 18*x + C
definite integral: -14*x**6 from 0 to 3  →  -4374
```

실제 학습에서는 정답만이 아니라 항별 풀이 과정을 쓰게 하고, 두 자리 이상 숫자는 자릿수로 쪼개서 넣습니다. 같은 미분 문제가 모델에게는 이렇게 보입니다.

```
derivative: -1 2*x**4 - 5*x - 6
→  d(-1 2*x**4) = -1 2*4*x**3 = -4 8*x**3 ; d(-5*x) = -5 ; d(-6) = 0 ; answer: -4 8*x**3 - 5
```

예시 문제지: [docs/sample_problem_sheet.md](docs/sample_problem_sheet.md) (GitHub에서 수식으로 보임), [docs/sample_problem_sheet.tex](docs/sample_problem_sheet.tex) (Overleaf에 올리면 PDF로 출력).
두 파일은 `python src/make_dataset.py --count 1000`으로 생성했습니다(기본값 `--count 10000`과 다름).

## 실행 방법

```bash
pip install -r requirements.txt
python src/make_dataset.py                              # data/ 에 문제 3만 개 + 일반화 시험 문제 + 문제지 생성
python src/make_dataset.py --count 1000                 # docs/ 예시 문제지와 같은 시드로 재생성
python src/train.py                                     # t5-small 학습 + 정답률 측정 (GPU 권장)
python src/solve.py --model-dir model/fine_tuned_model  # 직접 문제 내 보기
```

Colab에서는 런타임을 GPU로 바꾸고 저장소를 내려받은 뒤 같은 명령을 `!`를 붙여 실행하면 됩니다.
더 큰 모델은 `python src/train.py --model-name t5-base`처럼 고를 수 있으며, 평가·시연 기본 빔 수는 `--num-beams`(기본값 `1`)로 맞출 수 있습니다.
학습이 끝나면 정답률과 유형별 문제 수·정답 수가 `model/fine_tuned_model/accuracy.json`에 저장됩니다. 모델 가중치는 용량이 커서 저장소에 넣지 않았습니다.
로컬에 없는 `--model-dir` 경로를 지정하면 외부 허브를 조회하지 않고 안내 메시지와 함께 종료됩니다.

### 개발 및 오프라인 테스트

```bash
pip install -r requirements-dev.txt
python -m compileall -q src tests
pytest -q
bash -n .githooks/pre-push && ./.githooks/pre-push
```

로컬 push 전 자동 검사를 켜려면 아래 명령을 한 번 실행하세요.

```bash
git config core.hooksPath .githooks
```

### 외운 것과 배운 것을 구분하기 (일반화 실험)

정답만 보여 주면 모델은 "이 문제엔 이 답"을 외우기 쉽습니다. 그래서 규칙 자체를 배우도록 세 가지를 바꿨고, 실제로 배웠는지 따로 시험합니다.

1. **풀이 과정을 학습**: 답만이 아니라 항마다 `계수×차수`, `계수/(차수+1)`을 쓰는 과정과 정적분의 `F(b) - F(a)`까지 쓰게 합니다. 한 번에 답을 맞히는 대신 작은 계산을 차례로 하게 되어 규칙을 따라가기 쉬워집니다. 채점은 마지막 `answer:` 뒤만 봅니다.
2. **숫자를 자릿수로 쪼개기**: T5 토크나이저는 `48`, `384` 같은 숫자를 아무렇게나 한 덩어리로 묶어서, 처음 보는 숫자는 계산할 방법이 없습니다. `4 8`, `3 8 4`처럼 한 자리씩 넣으면 자릿수 단위로 계산을 배울 수 있습니다.
3. **처음 보는 범위로 시험**: 학습은 계수 1~20, 차수 0~10으로만 하고, 시험 문제는 계수 21~50(`ood_coef`)과 차수 11~15(`ood_degree`)로 따로 만듭니다. 외운 모델은 여기서 정답률이 크게 떨어지고, 규칙을 배운 모델은 덜 떨어집니다.

학습이 끝나면 `accuracy.json`에 세 범위의 정답률과 유형별 집계가 나란히 저장됩니다.

```json
{
  "in": {
    "derivative": 0.0,
    "indefinite": 0.0,
    "definite": 0.0,
    "overall": 0.0,
    "counts": {
      "derivative": {"correct": 0, "total": 0},
      "indefinite": {"correct": 0, "total": 0},
      "definite": {"correct": 0, "total": 0},
      "overall": {"correct": 0, "total": 0}
    }
  },
  "ood_coef": {"...": "..."},
  "ood_degree": {"...": "..."}
}
```

1·2번은 옵션으로 끌 수 있어서, 같은 데이터로 바꾸기 전과 후를 비교할 수 있습니다.

```bash
python src/train.py --no-steps --no-split-digits --output-dir model/baseline   # 정답만 학습 (예전 방식)
python src/train.py --output-dir model/improved                               # 풀이 과정 + 자릿수 쪼개기
```

## 내가 맡은 역할

개인 프로젝트로, 처음부터 끝까지 혼자 했습니다.

- 주제 선정: 미적분 세특 탐구로, 언어 모델이 수학 계산 규칙을 배울 수 있는지 실험
- 데이터 생성: SymPy로 정답이 확실한 미분·적분 문제를 자동으로 만드는 코드 작성
- 모델 학습 코드 작성: Colab GPU에서 T5 모델을 파인튜닝할 수 있는 코드 작성 (개편된 코드의 GPU 학습 결과는 아직 소유자 실행 대기 중)
- 2026년 12월~2027년 1월: 2년 전 코드를 AI 코딩 도구와 함께 다시 점검하고 개선 (아래 "개선하면서 바꾼 점")

## 개선하면서 바꾼 점

**학습·평가가 제대로 되도록 고친 것**
- 정답(라벨)의 빈칸을 패딩 토큰 그대로 학습하던 것을 `-100`으로 바꿔 손실 계산에서 뺐습니다. 예전에는 모델이 정답보다 "빈칸 채우기"를 더 많이 배웠습니다.
- 학습 때와 풀 때의 입력 형식을 하나로 맞췄습니다. 예전에는 학습은 `∫[5*x**3] dx`로 하고, 풀 때는 `문제: 부정적분 문제: ∫[...]`처럼 학습 때 본 적 없는 말을 붙여 넣었습니다. 이제 두 단계가 같은 `problems.py`를 씁니다.
- `∫` 기호와 한글 대신 `derivative:`, `integrate:` 같은 영어 작업 이름을 붙였습니다. 학습 시작 시 전체 데이터를 대상으로 미등록 문자와 입력(`96`)·정답(`320`, `--no-steps`는 `128`) 토큰 길이 제한을 검사합니다.
- T5는 fp16에서 값이 넘쳐 손실이 nan이 되기 쉬워서, 지원되는 GPU에서는 bf16을 쓰고 아니면 fp32로 학습합니다.
- 일반화 시험(`load_ood`)과 검증 평가 세트에서 세 문제 유형이 고르게 뽑히도록 고정 시드 균형 샘플링을 적용하고, 유형별 정답 수·전체 수를 결과 JSON에 기록합니다.
- 평가(`train.py`)와 시연(`solve.py`)의 기본 생성 빔 수를 `DEFAULT_NUM_BEAMS`(`1`)로 맞추고 `format.json`을 통해 공유합니다.

**채점 안전성과 정확성**
- 모델 출력 해석에서 `sympify`/`eval`을 제거하고 Python `ast` 기반의 제한된 다항식 파서(`src/safe_expr.py`)를 적용해 비정상 구문·과대 지수·중첩 괄호·미허용 연산을 거부합니다.
- 적분상수 규칙을 엄격히 확인합니다: 부정적분은 `+ C` 필수(`+C`, `+ C` 공백 허용), 미분·정적분은 `+ C`가 붙으면 오답 처리합니다.

**데이터**
- "적분"과 "부정적분" 생성 함수가 완전히 같아서 같은 문제가 두 번 들어가던 것을 하나로 합쳤습니다.
- 구간이 없어서 부정적분과 똑같던 "정적분"에 실제 구간(예: `from -2 to 1`)을 넣었습니다.
- `ax^n` 한 항뿐이던 문제를 1~3개 항의 다항식으로 넓혔습니다.
- 1만 번 만든 뒤 중복을 버려서 1만 개보다 적게 나오던 것을, 중복 없이 정확히 원하는 개수가 될 때까지 만들도록 바꿨습니다. `--seed`로 같은 데이터를 다시 만들 수 있습니다.
- 일반 미적분 함수 대신 다항식 전용 연산(`Poly`)을 써서 생성 속도를 높였습니다(기존 메모 기준 약 5배 빨라짐, 현 환경에서 재측정 필요).

**사람이 보기 편하게**
- 문제와 정답을 LaTeX로도 저장하고, 문제지(마크다운·LaTeX)를 자동으로 만듭니다. 마크다운은 GitHub·노션·옵시디언에서 바로 수식으로 보이고, `.tex`는 PDF로 뽑을 수 있습니다.
- 모델 답도 LaTeX로 바꿔서 정답과 나란히 보여 줍니다. 수식으로 해석할 수 없는 출력은 `solve.py`에서는 그대로, `samples.md`에서는 끝 60자까지 보여 줘서 틀린 걸 알 수 있습니다.

**효율과 유지보수**
- 기본 모델을 `t5-large`(약 7억 파라미터)에서 `t5-small`(약 6천만)으로 바꿨습니다. 짧은 수식 변환이라 작은 모델로 충분하고, 학습 시간과 GPU 메모리가 크게 줄어듭니다.
- 모든 문장을 256토큰으로 채우던 패딩을 배치마다 필요한 만큼만 하도록 바꿨습니다.
- `requirements.txt`에 누락됐던 `accelerate`와 검증된 버전 범위를 추가하고, 오프라인 `pytest` 스위트와 `.githooks/pre-push`를 갖췄습니다.

## 한계

- 다항식 미분·적분만 다룹니다. 삼각함수, 지수·로그 함수는 아직 없습니다.
- 풀이 과정과 자릿수 쪼개기를 넣어도 언어 모델이 계산을 완벽히 일반화하지는 못합니다. 특히 처음 보는 큰 계수·차수에서는 정답률이 떨어질 수 있고, 그 차이를 `accuracy.json`의 `ood_coef`, `ood_degree` 값으로 확인합니다.
- 현재 저장소에는 개편된 코드의 실제 GPU 학습 결과(`accuracy.json`, `samples.md`)와 실제 `t5-small` 토크나이저 검증 결과가 아직 없으며, 소유자의 GPU 실행을 기다리고 있습니다.
