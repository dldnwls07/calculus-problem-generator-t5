"""미분·적분 문제 생성과 채점을 한 곳에 모은 모듈.

make_dataset.py(학습 데이터 만들기), train.py(정답률 평가), solve.py(문제 풀기)가
모두 이 모듈을 써서 문제 형식이 어긋나지 않게 합니다.
"""
import random

from sympy import Integer, Poly, Symbol, latex, simplify, sympify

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


# ---- 사람이 보는 LaTeX 표기 ----
# 모델은 T5 토크나이저가 읽을 수 있는 ASCII 형식(예: "integrate: 3*x**2")으로 학습하고,
# 사람에게 보여 줄 때만 LaTeX(예: \int 3x^{2}\,dx)로 바꿉니다.
# T5 토크나이저에는 { } \ 같은 LaTeX 문자가 없어서, LaTeX를 그대로 학습시키면 모델이 답을 쓸 수 없습니다.
NAMES = {'derivative': '미분', 'indefinite': '부정적분', 'definite': '정적분'}


def _expr_latex(text):
    return latex(sympify(text, locals={'x': x}), order='lex')


def _wrapped(text):
    """항이 여러 개이거나 음수일 때만 괄호로 감쌈: 3x^2 → 3 x^{2}, 3x^2+1 → \\left(3 x^{2} + 1\\right)"""
    expr = sympify(text, locals={'x': x})
    body = latex(expr, order='lex')
    return rf'\left({body}\right)' if expr.is_Add or body.startswith('-') else body


def problem_to_latex(question):
    """모델 입력 문장 → LaTeX 문제식. 예) 'derivative: 3*x**2' → '\\frac{d}{dx}\\left(3 x^{2}\\right)'"""
    for problem_type, prefix in PREFIX.items():
        head = f'{prefix}: '
        if not question.startswith(head) or (problem_type == 'indefinite' and ' from ' in question):
            continue
        body = question[len(head):]
        if problem_type == 'derivative':
            return rf'\frac{{d}}{{dx}} {_wrapped(body)}'
        if problem_type == 'indefinite':
            return rf'\int {_wrapped(body)}\,dx'
        expr, bounds = body.split(' from ')
        a, b = bounds.split(' to ')
        return rf'\int_{{{a}}}^{{{b}}} {_wrapped(expr)}\,dx'
    raise ValueError(f'알 수 없는 문제 형식: {question}')


def answer_to_latex(answer):
    """정답이나 모델 답(ASCII) → LaTeX. 수식으로 못 읽으면 None."""
    has_c = answer.rstrip().endswith('+ C')
    try:
        expr = sympify(answer.replace('+ C', '').strip(), locals={'x': x})
        if not expr.free_symbols <= {x}:  # x 말고 다른 글자가 섞이면 수식이 아닌 것으로 봄
            return None
        body = latex(expr, order='lex')
    except Exception:
        return None
    return body + (' + C' if has_c else '')


def problem_type_of(question):
    for problem_type, prefix in PREFIX.items():
        if question.startswith(prefix + ':'):
            return problem_type
    return None


def new_rng(seed=None):
    return random.Random(seed)
