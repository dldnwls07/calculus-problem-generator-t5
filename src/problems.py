"""미분·적분 문제 생성과 채점을 한 곳에 모은 모듈.

make_dataset.py(학습 데이터 만들기), train.py(정답률 평가), solve.py(문제 풀기)가
모두 이 모듈을 써서 문제 형식이 어긋나지 않게 합니다.
"""
import random

from sympy import Integer, Poly, Symbol, simplify, sympify

x = Symbol('x')

# 모델 입력 앞에 붙이는 작업 이름 (T5는 "작업: 입력" 형식으로 배우는 모델)
# ∫ 같은 기호나 한글은 T5 영어 토크나이저가 제대로 쪼개지 못하므로 영어·ASCII로만 씀
PREFIX = {
    'derivative': 'derivative',
    'indefinite': 'integrate',
    'definite': 'definite integral',
}
PROBLEM_TYPES = tuple(PREFIX)


def random_polynomial(rng, max_terms=3, max_degree=10, max_coef=20):
    """1~max_terms개 항으로 된 다항식. 예전에는 a*x**n 한 항뿐이었음."""
    n_terms = rng.randint(1, max_terms)
    degrees = rng.sample(range(max_degree + 1), n_terms)
    expr = Integer(0)
    for d in degrees:
        coef = 0
        while coef == 0:
            coef = rng.randint(-max_coef, max_coef)
        expr += coef * x**d
    return expr


def make_problem(problem_type, rng):
    """(모델 입력 문장, 정답 문자열)을 돌려줍니다."""
    poly = random_polynomial(rng)
    # 다항식 전용 Poly 연산이 일반 diff/integrate보다 훨씬 빠름 (결과는 같음)
    p = Poly(poly, x)
    if problem_type == 'derivative':
        return f'{PREFIX[problem_type]}: {poly}', str(p.diff(x).as_expr())
    if problem_type == 'indefinite':
        return f'{PREFIX[problem_type]}: {poly}', f'{p.integrate(x).as_expr()} + C'
    if problem_type == 'definite':
        # 예전 코드의 "정적분"은 구간이 없어서 부정적분과 똑같았음 → 실제 구간을 넣음
        a = rng.randint(-3, 2)
        b = rng.randint(a + 1, 3)
        antiderivative = p.integrate(x)
        return (f'{PREFIX[problem_type]}: {poly} from {a} to {b}',
                str(antiderivative.eval(b) - antiderivative.eval(a)))
    raise ValueError(f'모르는 문제 유형: {problem_type}')


def is_correct(prediction, answer):
    """모델 답이 정답과 수학적으로 같은지 SymPy로 확인 (항 순서가 달라도 정답 처리)."""
    def parse(text):
        text = text.replace('+ C', '').strip()
        return sympify(text, locals={'x': x})
    try:
        return simplify(parse(prediction) - parse(answer)) == 0
    except Exception:  # 모델이 수식이 아닌 문자열을 낸 경우
        return False


def new_rng(seed=None):
    return random.Random(seed)
