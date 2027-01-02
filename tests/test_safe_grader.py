"""안전한 AST 파서·채점기 및 적분상수 규칙 테스트."""
import pytest

import problems
import safe_expr

UNSAFE_AND_MALFORMED_INPUTS = [
    "__import__('math').sqrt(4)",
    "open('nonexistent')",
    "eval('1+1')",
    '(lambda: 1)()',
    '[x for x in [1]]',
    '1 << 1000000',
    'True',
    'None',
    '9**9**9',
    '9^9^9',
    '(9**9)**9',
    '2**10000',
    'x**1000',
    '((((((x+1)**2)**2)**2)**2)**2)**2',
    '(' * 60 + 'x' + ')' * 60,
    'x' + ' ' * 100000 + 'y',
    '1/0',
    'x/(x-x)',
    '0**-1',
    '1/(x+1) + 1/(x+2)',
    f'(({2**126}*x)**2)**25',
    '12*x # wrong',
    'x # + C',
    'x\n+ C',
    'x\r+ C',
    'x\f+ C',
    'x\v+ C',
    '\uff58 + C',
    '1_0*x',
    'integrate(3*x**2, x)',
    'integrate(3*x**2, x) + C',
    'diff(x**3, x)',
    '3*x + C + C',
    '+ C',
    '3*x - C',
    '3*x + c',
]


@pytest.mark.parametrize('text', UNSAFE_AND_MALFORMED_INPUTS)
def test_rejects_unsafe_and_malformed_inputs(text):
    # '+ C' 유무와 무관하게 is_correct() 내부 parse_safe_expr() 경로를 거치도록 두 유형 모두 검사
    assert not problems.is_correct(text, 'x**3 + C', problem_type='indefinite')
    assert not problems.is_correct(text, 'x**3', problem_type='derivative')
    assert problems.answer_to_latex(text) is None


def test_split_constant_rejects_oversized_whitespace_string():
    with pytest.raises(ValueError):
        safe_expr.split_constant_of_integration('x' + ' ' * 100000 + 'C')


@pytest.mark.parametrize(
    ('prediction', 'answer', 'problem_type', 'expected'),
    [
        ('x**3 + C', 'x**3 + C', 'indefinite', True),
        ('x**3+C', 'x**3 + C', 'indefinite', True),
        ('x**3 +C', 'x**3 + C', 'indefinite', True),
        ('x**3 +  C', 'x**3 + C', 'indefinite', True),
        ('x^3 + C', 'x**3 + C', 'indefinite', True),
        ('1 + 3*x^2 + C', '3*x**2 + 1 + C', 'indefinite', True),
        ('0.5*x**2 + C', 'x**2/2 + C', 'indefinite', True),
        ('3*x**2/2 + C', '3/2*x**2 + C', 'indefinite', True),
        ('x**3', 'x**3 + C', 'indefinite', False),
        ('x**3', 'x**3 + C', None, False),
        ('3*x**2 + C', '3*x**2', 'derivative', False),
        ('3*x**2+C', '3*x**2', 'derivative', False),
        ('12 + C', '12', 'definite', False),
        ('12 + C', '12', None, False),
        ('-x^2', '-x**2', 'derivative', True),
        ('1 + 2^3', '9', 'definite', True),
        ('2^-3', '1/8', 'definite', True),
        ('0^0', '1', 'definite', True),
        ('d(x**3) = 3*x**2 ; answer: 3*x**2', '3*x**2', 'derivative', True),
    ],
)
def test_constant_of_integration_and_math_equivalence(prediction, answer, problem_type, expected):
    assert problems.is_correct(prediction, answer, problem_type=problem_type) is expected


def test_answer_to_latex_normalizes_constant_spacing():
    assert problems.answer_to_latex('x**3+C') == 'x^{3} + C'
    assert problems.answer_to_latex('answer: 2*x +  C') == '2 x + C'


def test_invalid_ground_truth_and_arguments_raise_value_error():
    with pytest.raises(ValueError):
        problems.is_correct('x', 'invalid(x)', problem_type='derivative')
    with pytest.raises(ValueError):
        problems.is_correct('x', 'x', problem_type='unknown')
    with pytest.raises(ValueError):
        safe_expr.is_safe_equal('x', 'x', require_constant=1)
    with pytest.raises(ValueError):
        problems.parse_question('definite integral: x from 1_0 to 20')
    with pytest.raises(ValueError):
        problems.parse_question('definite integral: x from +1 to 2')


def test_generated_problems_round_trip_and_grade_cleanly():
    rng = problems.new_rng(123)
    for dist in problems.DISTRIBUTIONS:
        for problem_type in problems.PROBLEM_TYPES:
            for _ in range(50):
                question, answer = problems.make_problem(problem_type, rng, dist)
                steps = problems.solution_steps(question)
                assert problems.is_correct(answer, answer, problem_type=problem_type)
                assert problems.is_correct(steps, answer, problem_type=problem_type)
                assert problems.answer_to_latex(answer) is not None
                assert problems.from_model_text(problems.to_model_text(question, True), True) == question
                assert problems.from_model_text(problems.to_model_text(steps, True), True) == steps
                assert problems.steps_to_latex(question)
