"""미분·적분 문제 생성, 풀이 과정, 채점, LaTeX 변환을 한 곳에 모은 모듈.

make_dataset.py(학습 데이터 만들기), train.py(학습·정답률 평가), solve.py(문제 풀기)가
모두 이 모듈을 써서 문제 형식이 어긋나지 않게 합니다.

세 가지 문자열 형식이 있습니다.
- 문제 문장(ASCII): "derivative: 18*x**10"  ← 데이터에 저장하는 기본 형식
- 모델용 문장: 숫자를 자릿수로 쪼갠 것   "derivative: 1 8*x**1 0"
- 사람용 LaTeX:                           "\\frac{d}{dx} 18 x^{10}"
"""
import random
import re

from sympy import Integer, Poly, Rational, latex

from safe_expr import (extract_answer, is_safe_equal, parse_safe_expr, split_constant_of_integration, x)

# 모델 입력 앞에 붙이는 작업 이름 (T5는 "작업: 입력" 형식으로 배우는 모델)
# ∫ 같은 기호나 한글은 T5 영어 토크나이저가 제대로 쪼개지 못하므로 영어·ASCII로만 씀
PREFIX = {
    'derivative': 'derivative',
    'indefinite': 'integrate',
    'definite': 'definite integral',
}
PROBLEM_TYPES = tuple(PREFIX)
NAMES = {'derivative': '미분', 'indefinite': '부정적분', 'definite': '정적분'}
# 진입점 간 import 금지 규칙에 따라 train.py와 solve.py가 공유하는 기본 생성 빔 수
DEFAULT_NUM_BEAMS = 1
_INT_PATTERN = re.compile(r'-?\d+')

# ---- 문제 범위 ----
# 학습(in): 계수 절댓값 1~20, 차수 0~10
# 일반화 시험용(out-of-distribution): 학습 때 한 번도 안 나온 범위
#   ood_coef:   계수 절댓값 21~50 (차수는 학습과 같음)
#   ood_degree: 차수 11~15인 항이 반드시 하나 들어감 (계수는 학습과 같음)
DISTRIBUTIONS = {
    'in': {'coef': (1, 20), 'degree': (0, 10), 'must_degree': None},
    'ood_coef': {'coef': (21, 50), 'degree': (0, 10), 'must_degree': None},
    'ood_degree': {'coef': (1, 20), 'degree': (0, 15), 'must_degree': (11, 15)},
}


def random_polynomial(rng, dist='in', max_terms=3):
    """1~max_terms개 항으로 된 다항식. 예전에는 a*x**n 한 항뿐이었음."""
    cfg = DISTRIBUTIONS[dist]
    n_terms = rng.randint(1, max_terms)
    lo, hi = cfg['degree']
    if cfg['must_degree']:
        first = rng.randint(*cfg['must_degree'])
        others = [d for d in range(lo, hi + 1) if d != first]
        degrees = [first] + rng.sample(others, n_terms - 1)
    else:
        degrees = rng.sample(range(lo, hi + 1), n_terms)
    expr = Integer(0)
    for d in degrees:
        coef = rng.randint(*cfg['coef']) * rng.choice((-1, 1))
        expr += coef * x**d
    return expr


def _definite_integral(expr, a, b):
    """정적분의 부정적분 다항식과 F(b), F(a), F(b)-F(a)를 계산합니다."""
    poly = expr if isinstance(expr, Poly) else Poly(expr, x)
    antiderivative = poly.integrate(x)
    fb, fa = antiderivative.eval(b), antiderivative.eval(a)
    return antiderivative, fb, fa, fb - fa


def make_problem(problem_type, rng, dist='in'):
    """(문제 문장, 정답 문자열)을 돌려줍니다."""
    poly = random_polynomial(rng, dist)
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
        _, _, _, value = _definite_integral(p, a, b)
        return f'{PREFIX[problem_type]}: {poly} from {a} to {b}', str(value)
    raise ValueError(f'모르는 문제 유형: {problem_type}')


def parse_question(question):
    """문제 문장 → (유형, 다항식, 하한, 상한). 정적분이 아니면 하한·상한은 None."""
    for problem_type, prefix in PREFIX.items():
        head = f'{prefix}: '
        if question.startswith(head):
            body = question[len(head):]
            if problem_type == 'definite':
                parts = body.split(' from ')
                if len(parts) != 2:
                    raise ValueError(f'알 수 없는 정적분 형식: {question}')
                expr, bounds = parts
                bound_parts = bounds.split(' to ')
                if len(bound_parts) != 2:
                    raise ValueError(f'알 수 없는 적분 구간 형식: {question}')
                a, b = bound_parts
                if not (_INT_PATTERN.fullmatch(a) and _INT_PATTERN.fullmatch(b)):
                    raise ValueError(f'알 수 없는 적분 구간 정수: {question}')
                return problem_type, parse_safe_expr(expr), int(a), int(b)
            return problem_type, parse_safe_expr(body), None, None
    raise ValueError(f'알 수 없는 문제 형식: {question}')


# ---- 풀이 과정 ----
# 정답만 주면 모델이 "숫자 패턴"을 외우기 쉬움.
# 항마다 규칙을 적용하는 과정을 같이 쓰게 하면, 모델이 거듭제곱 미분·적분 규칙 자체를 배움.
def _terms(expr):
    """다항식의 항을 차수 내림차순으로 (계수, 차수) 목록으로."""
    return [(coef, n) for (n,), coef in Poly(expr, x).terms()]


def _power(n):
    return 'x' if n == 1 else f'x**{n}'


def _step_derivative(coef, n):
    term = str(coef * x**n)
    if n == 0:
        return f'd({term}) = 0'
    if n == 1:
        return f'd({term}) = {coef}'
    return f'd({term}) = {coef}*{n}*{_power(n - 1)} = {coef * n * x**(n - 1)}'


def _step_integral(coef, n):
    term = str(coef * x**n)
    result = Rational(coef, n + 1) * x**(n + 1)
    if n == 0:
        return f'int({term}) = {result}'
    return f'int({term}) = {coef}/{n + 1}*{_power(n + 1)} = {result}'


def solution_steps(question):
    """문제 문장 → 풀이 과정 + 최종 답 (ASCII). 마지막은 항상 'answer: 정답'.

    예) 'derivative: 3*x**4 - 5*x' →
        'd(3*x**4) = 3*4*x**3 = 12*x**3 ; d(-5*x) = -5 ; answer: 12*x**3 - 5'
    """
    problem_type, expr, a, b = parse_question(question)
    terms = _terms(expr)
    if problem_type == 'derivative':
        steps = [_step_derivative(c, n) for c, n in terms]
        answer = str(Poly(expr, x).diff(x).as_expr())
    else:
        steps = [_step_integral(c, n) for c, n in terms]
        if problem_type == 'indefinite':
            antiderivative = Poly(expr, x).integrate(x)
            answer = f'{antiderivative.as_expr()} + C'
        else:
            antiderivative, fb, fa, value = _definite_integral(expr, a, b)
            steps += [f'F(x) = {antiderivative.as_expr()}', f'F({b}) = {fb}', f'F({a}) = {fa}']
            answer = str(value)
    return ' ; '.join(steps + [f'answer: {answer}'])


# ---- 숫자 자릿수 쪼개기 ----
# T5 토크나이저는 "180" 같은 수를 한 덩어리 토큰으로 읽어서, 모델이 18*10=180 같은 곱셈을
# 숫자 조합마다 따로 외워야 함. "1 8 0"처럼 자릿수로 쪼개면 자릿수 단위 계산을 배우기 쉬움.
_DIGITS = re.compile(r'\d{2,}')
_SPACED_DIGITS = re.compile(r'(?<=\d) (?=\d)')


def split_digits(text):
    return _DIGITS.sub(lambda m: ' '.join(m.group()), text)


def join_digits(text):
    return _SPACED_DIGITS.sub('', text)


def to_model_text(text, digits):
    return split_digits(text) if digits else text


def from_model_text(text, digits):
    return join_digits(text) if digits else text


# ---- 채점 ----
def is_correct(prediction, answer, problem_type=None):
    """모델 답이 정답과 수학적으로 같고 적분상수 규칙을 지키는지 확인합니다.

    prediction에 풀이 과정이 섞여 있으면 마지막 'answer:' 뒤만 봅니다.
    problem_type이 지정되면 부정적분('indefinite')에만 '+ C'를 필수로 요구합니다.
    """
    if problem_type is not None and problem_type not in PROBLEM_TYPES:
        raise ValueError(f'모르는 문제 유형: {problem_type}')
    require_constant = (problem_type == 'indefinite') if problem_type is not None else None
    return is_safe_equal(prediction, answer, require_constant=require_constant)


# ---- 사람이 보는 LaTeX 표기 ----
# 모델은 T5 토크나이저가 읽을 수 있는 ASCII 형식으로 학습하고, 사람에게 보여 줄 때만 LaTeX로 바꿉니다.
# T5 토크나이저에는 { } \ 같은 LaTeX 문자가 없어서, LaTeX를 그대로 학습시키면 모델이 답을 쓸 수 없습니다.
def _tex(expr):
    return latex(expr, order='lex')


def _wrapped(expr):
    """항이 여러 개이거나 음수일 때만 괄호로 감쌈: 3x^2 → 3 x^{2}, 3x^2+1 → \\left(3 x^{2} + 1\\right)"""
    body = _tex(expr)
    return rf'\left({body}\right)' if expr.is_Add or body.startswith('-') else body


def problem_to_latex(question):
    """문제 문장 → LaTeX 문제식. 예) 'derivative: 3*x**2' → '\\frac{d}{dx} 3 x^{2}'"""
    problem_type, expr, a, b = parse_question(question)
    if problem_type == 'derivative':
        return rf'\frac{{d}}{{dx}} {_wrapped(expr)}'
    if problem_type == 'indefinite':
        return rf'\int {_wrapped(expr)}\,dx'
    return rf'\int_{{{a}}}^{{{b}}} {_wrapped(expr)}\,dx'


def answer_to_latex(answer):
    """정답이나 모델 답(ASCII) → LaTeX. 수식으로 못 읽으면 None."""
    try:
        raw = extract_answer(answer)
        body, has_c = split_constant_of_integration(raw)
        expr = parse_safe_expr(body)
        tex = _tex(expr)
    except ValueError:
        return None
    return tex + (' + C' if has_c else '')


def steps_to_latex(question):
    """문제 문장 → 사람이 읽는 풀이 과정 LaTeX 줄 목록 (문제지 정답란용)."""
    problem_type, expr, a, b = parse_question(question)
    lines = []
    for coef, n in _terms(expr):
        term = coef * x**n
        if problem_type == 'derivative':
            if n == 0:
                lines.append(rf'\frac{{d}}{{dx}} {_wrapped(term)} = 0')
            elif n == 1:
                lines.append(rf'\frac{{d}}{{dx}} {_wrapped(term)} = {coef}')
            else:
                lines.append(rf'\frac{{d}}{{dx}} {_wrapped(term)} = {coef} \cdot {n} \, {_tex(x**(n - 1))}'
                             rf' = {_tex(coef * n * x**(n - 1))}')
        else:
            result = Rational(coef, n + 1) * x**(n + 1)
            lines.append(rf'\int {_wrapped(term)}\,dx = \frac{{{coef}}}{{{n + 1}}} {_tex(x**(n + 1))}'
                         rf' = {_tex(result)}')
    if problem_type == 'definite':
        antiderivative, fb, fa, value = _definite_integral(expr, a, b)
        lines.append(rf'F(x) = {_tex(antiderivative.as_expr())}')
        lines.append(rf'F({b}) - F({a}) = {_tex(fb)} - {_wrapped(fa)} = {_tex(value)}')
    return lines


def new_rng(seed=None):
    return random.Random(seed)
