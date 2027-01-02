"""신뢰할 수 없는 수식 문자열을 안전하게 파싱하고 비교하는 모듈.

sympify/eval 대신 Python ast 모듈로 허용된 다항식(유리수 계수) 노드만 해석해
임의 코드 실행과 지수 폭탄·유리식 분모 폭발 같은 자원 고갈을 막습니다.
"""
import ast
import math
import re

from sympy import Integer, Poly, Rational, Symbol, expand

x = Symbol('x')

MAX_EXPR_LENGTH = 512
MAX_PAREN_DEPTH = 32
MAX_AST_DEPTH = 32
MAX_AST_NODES = 128
MAX_EXPONENT = 30
MAX_DEGREE = 50
MAX_INT_BITS = 128
MAX_ABS_FLOAT = 1e12

_TRAILING_CONST_C = re.compile(r'\+[ \t]*C$')


def extract_answer(model_output):
    """풀이 과정이 섞인 모델 출력에서 최종 답만 꺼냄. 'answer:'가 없으면 전체를 답으로 봄."""
    if not isinstance(model_output, str):
        raise ValueError('모델 출력은 문자열이어야 합니다.')
    return model_output.rsplit('answer:', 1)[-1].strip()


def _check_ascii_text(text, max_length):
    if not isinstance(text, str):
        raise ValueError('수식 입력은 문자열이어야 합니다.')
    stripped = text.strip(' \t')
    if not stripped or len(stripped) > max_length:
        raise ValueError('수식이 비어 있거나 길이가 허용 한도를 초과했습니다.')
    if not stripped.isascii():
        raise ValueError('수식은 ASCII 문자만 허용합니다.')
    if any(ch in stripped for ch in ('\n', '\r', '\f', '\v', ';', '#', '_')):
        raise ValueError('수식에 허용되지 않는 문자가 포함되어 있습니다.')
    return stripped


def _check_paren_depth(text):
    depth = 0
    for ch in text:
        if ch == '(':
            depth += 1
            if depth > MAX_PAREN_DEPTH:
                raise ValueError('괄호 중첩 깊이가 허용 한도를 초과했습니다.')
        elif ch == ')':
            depth -= 1
            if depth < 0:
                raise ValueError('괄호 짝이 맞지 않습니다.')
    if depth != 0:
        raise ValueError('괄호 짝이 맞지 않습니다.')


def split_constant_of_integration(text):
    """끝의 '+ C' 또는 '+C'를 최대 한 번만 분리해 (본문, 포함 여부)를 반환합니다."""
    stripped = _check_ascii_text(text, MAX_EXPR_LENGTH + 16)
    if not stripped.endswith('C'):
        return stripped, False
    match = _TRAILING_CONST_C.search(stripped)
    if match is None:
        return stripped, False
    return stripped[:match.start()].strip(' \t'), True


def _measure_and_check_poly(expr):
    """유리수 계수 다항식을 정규화하고 (식, 차수, 최대 분자 비트수, 최대 분모 비트수)를 반환합니다."""
    poly = Poly(expand(expr), x)
    terms = poly.terms()
    if not terms:
        return Integer(0), 0, 1, 1
    max_deg = 0
    max_p_bits = 1
    max_q_bits = 1
    for (deg,), coeff in terms:
        if not coeff.is_Rational:
            raise ValueError('허용되지 않는 계수 형식입니다.')
        p_bits = max(1, abs(int(coeff.p)).bit_length())
        q_bits = max(1, abs(int(coeff.q)).bit_length())
        if p_bits > MAX_INT_BITS or q_bits > MAX_INT_BITS:
            raise ValueError('수식 계산 결과의 숫자가 허용 크기를 초과했습니다.')
        max_deg = max(max_deg, int(deg))
        max_p_bits = max(max_p_bits, p_bits)
        max_q_bits = max(max_q_bits, q_bits)
    if max_deg > MAX_DEGREE:
        raise ValueError('수식 차수가 허용 한도를 초과했습니다.')
    return poly.as_expr(), max_deg, max_p_bits, max_q_bits


def _eval_node(node, depth, state):
    """(SymPy 식, 차수, 최대 분자 비트수, 최대 분모 비트수, 변수 x 포함 여부)를 반환합니다."""
    state['nodes'] += 1
    if depth > MAX_AST_DEPTH or state['nodes'] > MAX_AST_NODES:
        raise ValueError('수식의 중첩 깊이 또는 노드 수가 허용 한도를 초과했습니다.')

    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool):
            raise ValueError('불리언 상수는 허용되지 않습니다.')
        if isinstance(value, int):
            p_bits = max(1, abs(value).bit_length())
            if p_bits > MAX_INT_BITS:
                raise ValueError('정수 리터럴이 허용 크기를 초과했습니다.')
            return Integer(value), 0, p_bits, 1, False
        if isinstance(value, float):
            if not math.isfinite(value) or abs(value) > MAX_ABS_FLOAT:
                raise ValueError('실수 리터럴이 허용 범위를 벗어났습니다.')
            # 1e-1000 같은 극소 실수는 Python 파싱 단계에서 0.0으로 언더플로되어 Integer(0)으로 처리됩니다.
            rational = Rational(str(value))
            normalized_expr, deg, p_bits, q_bits = _measure_and_check_poly(rational)
            return normalized_expr, deg, p_bits, q_bits, False
        raise ValueError('허용되지 않는 상수 형식입니다.')

    if isinstance(node, ast.Name):
        if node.id == 'x' and isinstance(node.ctx, ast.Load):
            return x, 1, 1, 1, True
        raise ValueError(f'허용되지 않는 식별자입니다: {node.id}')

    if isinstance(node, ast.UnaryOp):
        operand, deg, p_bits, q_bits, has_x = _eval_node(node.operand, depth + 1, state)
        if isinstance(node.op, ast.UAdd):
            return operand, deg, p_bits, q_bits, has_x
        if isinstance(node.op, ast.USub):
            return -operand, deg, p_bits, q_bits, has_x
        raise ValueError('허용되지 않는 단항 연산자입니다.')

    if isinstance(node, ast.BinOp):
        left, l_deg, l_p_bits, l_q_bits, l_has_x = _eval_node(node.left, depth + 1, state)
        right, r_deg, r_p_bits, r_q_bits, r_has_x = _eval_node(node.right, depth + 1, state)
        has_x = l_has_x or r_has_x

        if isinstance(node.op, ast.Add):
            result = left + right
        elif isinstance(node.op, ast.Sub):
            result = left - right
        elif isinstance(node.op, ast.Mult):
            if l_deg + r_deg > MAX_DEGREE:
                raise ValueError('수식 차수가 허용 한도를 초과했습니다.')
            result = left * right
        elif isinstance(node.op, ast.Div):
            # 분모에 변수 x가 섞인 유리식은 허용하지 않아 분모 차수 폭발을 원천 차단합니다.
            if r_has_x or not right.is_Rational:
                raise ValueError('분모에는 0이 아닌 상수만 허용됩니다.')
            if right == 0:
                raise ValueError('0으로 나눌 수 없습니다.')
            result = left / right
        elif isinstance(node.op, ast.Pow):
            if r_has_x or not right.is_Integer:
                raise ValueError('지수는 정수 상수여야 합니다.')
            exponent = int(right)
            if abs(exponent) > MAX_EXPONENT:
                raise ValueError('지수가 허용 한도를 초과했습니다.')
            if l_has_x and exponent < 0:
                raise ValueError('변수식의 음수 거듭제곱은 허용되지 않습니다.')
            if exponent < 0 and left == 0:
                raise ValueError('0의 음수 거듭제곱은 허용되지 않습니다.')
            abs_exp = abs(exponent)
            if l_deg * abs_exp > MAX_DEGREE:
                raise ValueError('수식 차수가 허용 한도를 초과했습니다.')
            # 거듭제곱 계산 전에 결과 계수·분모 비트 길이의 상한을 검사해 폭주를 막습니다.
            if abs_exp > 1 and max(l_p_bits, l_q_bits) > 1 and abs_exp * max(l_p_bits, l_q_bits) > MAX_INT_BITS:
                raise ValueError('거듭제곱 결과가 허용 크기를 초과했습니다.')
            # SymPy 관례대로 0**0은 1로 평가됩니다.
            result = left**exponent
        else:
            raise ValueError('허용되지 않는 이항 연산자입니다.')

        normalized_expr, deg, p_bits, q_bits = _measure_and_check_poly(result)
        return normalized_expr, deg, p_bits, q_bits, has_x

    raise ValueError('허용되지 않는 수식 구문입니다.')


def parse_safe_expr(text):
    """ASCII 문자열 수식을 AST로 검증해 유리수 계수 다항식(SymPy 식)으로 변환합니다."""
    stripped = _check_ascii_text(text, MAX_EXPR_LENGTH)
    _check_paren_depth(stripped)

    # Python에서 '^'는 비트 XOR로 우선순위가 낮으므로 파싱 전에 거듭제곱으로 정규화합니다.
    normalized = stripped.replace('^', '**')
    try:
        tree = ast.parse(normalized, mode='eval')
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise ValueError('수식 구문이 올바르지 않습니다.') from exc

    expr, _, _, _, _ = _eval_node(tree.body, 0, {'nodes': 0})
    return expr


def is_safe_equal(prediction, answer, require_constant=None):
    """예측 수식이 정답 수식과 수학적으로 같고 '+ C' 조건을 만족하는지 확인합니다.

    require_constant가 None이면 정답의 '+ C' 포함 여부와 일치해야 하며, bool이면 그 값을 강제합니다.
    정답(answer)이 손상된 경우 ValueError를 전파하고, 예측(prediction)이 잘못된 경우 False를 반환합니다.
    """
    if require_constant is not None and not isinstance(require_constant, bool):
        raise ValueError('require_constant는 bool 또는 None이어야 합니다.')

    ans_raw = extract_answer(answer)
    ans_body, ans_has_c = split_constant_of_integration(ans_raw)
    ans_expr = parse_safe_expr(ans_body)
    expected_c = ans_has_c if require_constant is None else require_constant

    try:
        pred_raw = extract_answer(prediction)
        pred_body, pred_has_c = split_constant_of_integration(pred_raw)
        if pred_has_c != expected_c:
            return False
        pred_expr = parse_safe_expr(pred_body)
        return expand(pred_expr - ans_expr) == 0
    except ValueError:
        return False
