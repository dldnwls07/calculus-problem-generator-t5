# 미분·적분 문제 생성 및 풀이 AI (T5 파인튜닝)

미분·적분 문제를 자동으로 만들고, 그 문제로 T5 언어 모델을 파인튜닝해 풀이를 생성해 보는 프로젝트입니다.
고등학교 수학(미적분) 세특 탐구로 진행했습니다.

## 쓴 기술

- Python
- SymPy: 다항식 미분·적분을 계산해 정답이 있는 문제 데이터 생성
- Hugging Face Transformers, Datasets: T5 모델 파인튜닝 (`t5-large`)
- Google Colab (GPU 학습)

## 구성

| 파일 | 하는 일 |
|---|---|
| `src/make_dataset.py` | `ax^n` 꼴 다항식으로 미분·적분·부정적분 문제를 종류별 1만 개씩 만들어 txt로 저장 (중복 제거) |
| `src/train.py` | txt에서 "문제/풀이" 쌍을 뽑아 8:2로 나누고 T5를 10 에폭 파인튜닝 (fp16, gradient checkpointing) |
| `src/solve.py` | 학습된 모델을 불러와 문제를 하나 만들고 모델이 쓴 풀이를 보여 줌 (콘솔 메뉴) |
| `notebooks/colab_notebook.ipynb` | 위 세 단계를 Colab에서 차례로 실행한 노트북 |

## 실행 방법

```bash
pip install -r requirements.txt
python src/make_dataset.py   # differentiation_problems.txt 등 3개 생성
```

1. 만든 txt 파일 3개를 한 폴더(예: `data/txt`)에 넣고 `src/train.py`의 `data_folder` 값을 그 경로로 바꿉니다.
2. `python src/train.py` 로 학습합니다. `t5-large`는 GPU가 필요해서 Colab 사용을 권합니다. 결과는 `model/fine_tuned_model`에 저장됩니다.
3. `src/solve.py`의 `model_path`를 학습된 모델 폴더로 바꾸고 `python src/solve.py`를 실행합니다.

학습된 모델 가중치는 용량이 커서 저장소에 넣지 않았습니다.

## 알게 된 점과 한계

- SymPy로 만든 문제라 정답이 정확한 학습 데이터를 대량으로 얻을 수 있었습니다.
- 문제 형태가 `ax^n` 하나뿐이라 모델이 배운 범위가 좁습니다.
- 학습 데이터에는 `문제: ` 접두어가 없지만 `solve.py`는 붙여서 넣기 때문에 입력 형식이 조금 다릅니다.
- T5 기본 토크나이저는 한글을 잘 다루지 못합니다. 한국어 지원 모델(예: KoT5)로 바꾸면 나아질 수 있습니다.

## 내가 맡은 역할

<!-- 우진이 채울 칸: 개인 프로젝트인지, 어떤 부분을 직접 했는지 -->
- (작성 예정)

## 정리하면서 바꾼 점

원래 파일 이름 `make.py`, `math_ai.py`, `Problem_create_solution.py`를 하는 일에 맞게 `make_dataset.py`, `train.py`, `solve.py`로 바꿨습니다. 코드 내용은 그대로입니다.
