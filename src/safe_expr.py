"""신뢰할 수 없는 수식 문자열을 안전하게 파싱하고 채점하는 모듈.

sympify/eval 대신 Python ast 모듈로 허용된 다항·유리 수식 노드만 해석해
임의 코드 실행과 지수 폭탄 같은 자원 고갈을 막습니다.
"""
import ast
import math
import re

from sympy import Integer, Rational, Symbol, cancel, expand

x = Symbol('x')

MAX_EXPR_LENGTH = 512
MAX_AST_DEPTH = 32
MAX_AST_NODES = 128
MAX_EXPONENT = 30
MAX_DEGREE = 50
MAX_INT_BITS = 128
MAX_ABS_FLOAT = 1e12

VALID_PROBLEM_TYPES = ('derivative', 'indefinite', 'definite')
_TRAILING_CONST_C = re.compile(r'\s*\+\s*C\s*$')


def extract_answer(model_output):
    """풀이 과정이 섞인 모델 출력에서 최종 답만 꺼냄. 'answer:'가 없으면 전체를 답으로 봄."""
    if not isinstance(model_output, str):
        raise ValueError('모델 출력은 문자열이어야 합니다.')
    return model_output.rsplit('answer:', 1)[-1].strip()


def split_constant_of_integration(text):
    """끝의 '+ C' 또는 '+C'를 최대 한 번만 분리해 (본문, 포함 여부)를 반환합니다."""
    if not isinstance(text, str):
        raise ValueError('수식 입력은 문자열이어야 합니다.')
    match = _TRAILING_CONST_C.search(text)
    if match is None:
        return text.strip(), False
    return text[:match.start()].strip(), True


def _check_rational_size(expr):
    if expr.is_Rational and (expr.p.bit_length() > MAX_INT_BITS or expr.q.bit_length() > MAX_INT_BITS):
        raise ValueError('수식 계산 결과의 숫자가 허용 크기를 초과했습니다.')


def _is_zero_expr(expr):
    if expr.is_polynomial(x):
        return expand(expr) == 0
    return cancel(expr) == 0


def _eval_node(node, depth, state):
    state['nodes'] += 1
    if depth > MAX_AST_DEPTH or state['nodes'] > MAX_AST_NODES:
        raise ValueError('수식의 중첩 깊이 또는 노드 수가 허용 한도를 초과했습니다.')

    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool):
            raise ValueError('불리언 상수는 허용되지 않습니다.')
        if isinstance(value, int):
            if abs(value).bit_length() > MAX_INT_BITS:
                raise ValueError('정수 리터럴이 허용 크기를 초과했습니다.')
            return Integer(value), 0
        if isinstance(value, float):
            if not math.isfinite(value) or abs(value) > MAX_ABS_FLOAT:
                raise ValueError('실수 리터럴이 허용 범위를 벗어났습니다.')
            rational = Rational(str(value))
            _check_rational_size(rational)
            return rational, 0
        raise ValueError('허용되지 않는 상수 형식입니다.')

    if isinstance(node, ast.Name):
        if node.id == 'x' and isinstance(node.ctx, ast.Load):
            return x, 1
        raise ValueError(f'허용되지 않는 식별자입니다: {node.id}')

    if isinstance(node, ast.UnaryOp):
        operand, degree = _eval_node(node.operand, depth + 1, state)
        if isinstance(node.op, ast.UAdd):
            return operand, degree
        if isinstance(node.op, ast.USub):
            return -operand, degree
        raise ValueError('허용되지 않는 단항 연산자입니다.')

    if isinstance(node, ast.BinOp):
        left, left_deg = _eval_node(node.left, depth + 1, state)
        right, right_deg = _eval_node(node.right, depth + 1, state)

        if isinstance(node.op, ast.Add):
            result, degree = left + right, max(left_deg, right_deg)
        elif isinstance(node.op, ast.Sub):
            result, degree = left - right, max(left_deg, right_deg)
        elif isinstance(node.op, ast.Mult):
            degree = left_deg + right_deg
            if degree > MAX_DEGREE:
                raise ValueError('수식 차수가 허용 한도를 초과했습니다.')
            result = left * right
        elif isinstance(node.op, ast.Div):
            if _is_zero_expr(right):
                raise ValueError('0으로 나눌 수 없습니다.')
            degree = left_deg + right_deg
            if degree > MAX_DEGREE:
                raise ValueError('수식 차수가 허용 한도를 초과했습니다.')
            result = left / right
        elif isinstance(node.op, ast.Pow):
            if not right.is_Integer:
                raise ValueError('지수는 정수여야 합니다.')
            exponent = int(right)
            if abs(exponent) > MAX_EXPONENT:
                raise ValueError('지수가 허용 한도를 초과했습니다.')
            if exponent < 0 and _is_zero_expr(left):
                raise ValueError('0의 음수 거듭제곱은 허용되지 않습니다.')
            if left_deg > 0:
                degree = left_deg * abs(exponent)
                if degree > MAX_DEGREE:
                    raise ValueError('수식 차수가 허용 한도를 초과했습니다.')
            else:
                if not left.is_Rational:
                    raise ValueError('거듭제곱 밑이 허용 형식이 아닙니다.')
                abs_exp = abs(exponent)
                if (abs(left.p) > 1 and abs_exp * abs(left.p).bit_length() > MAX_INT_BITS) or (
                    abs(left.q) > 1 and abs_exp * abs(left.q).bit_length() > MAX_INT_BITS
                ):
                    raise ValueError('거듭제곱 결과가 허용 크기를 초과했습니다.')
                degree = 0
            result = left**exponent
        else:
            raise ValueError('허용되지 않는 이항 연산자입니다.')

        _check_rational_size(result)
        return result, degree

    raise ValueError('허용되지 않는 수식 구문입니다.')


def parse_safe_expr(text):
    """문자열 수식을 AST로 검증해 SymPy 식으로 변환합니다."""
    if not isinstance(text, str):
        raise ValueError('수식 입력은 문자열이어야 합니다.')
    stripped = text.strip()
    if not stripped or len(stripped) > MAX_EXPR_LENGTH:
        raise ValueError('수식이 비어 있거나 길이가 허용 한도를 초과했습니다.')
    if any(ch in stripped for ch in ('\n', '\r', ';')):
        raise ValueError('수식에 허용되지 않는 문자가 포함되어 있습니다.')

    # Python에서 '^'는 비트 XOR로 우선순위가 낮으므로 파싱 전에 거듭제곱으로 정규화합니다.
    normalized = stripped.replace('^', '**')
    try:
        tree = ast.parse(normalized, mode='eval')
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise ValueError('수식 구문이 올바르지 않습니다.') from exc

    expr, _ = _eval_node(tree.body, 0, {'nodes': 0})
    return expr


def is_correct(prediction, answer, problem_type=None):
    """모델 답이 정답과 수학적으로 같고 적분상수 규칙을 지키는지 확인합니다.

    prediction에 풀이 과정이 섞여 있으면 마지막 'answer:' 뒤만 봅니다.
    problem_type이 지정되면 부정적분('indefinite')에만 '+ C'를 필수로 요구합니다.
    """
    if problem_type is not None and problem_type not in VALID_PROBLEM_TYPES:
        raise ValueError(f'모르는 문제 유형: {problem_type}')
    try:
        pred_raw = extract_answer(prediction)
        ans_raw = extract_answer(answer)
        pred_body, pred_has_c = split_constant_of_integration(pred_raw)
        ans_body, ans_has_c = split_constant_of_integration(ans_raw)

        expected_c = (problem_type == 'indefinite') if problem_type is not None else ans_has_c
        if pred_has_c != expected_c:
            return False

        pred_expr = parse_safe_expr(pred_body)
        ans_expr = parse_safe_expr(ans_body)
        return _is_zero_expr(pred_expr - ans_expr)
    except ValueError:
        return False
