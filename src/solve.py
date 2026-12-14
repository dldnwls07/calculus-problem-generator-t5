from transformers import T5Tokenizer, T5ForConditionalGeneration
from sympy.parsing.latex import parse_latex
from sympy import pretty
import random

def load_model(model_path):
    if "json" in model_path:
        print("Loading model from JSON format.")
        tokenizer = T5Tokenizer.from_pretrained(model_path)
        model = T5ForConditionalGeneration.from_pretrained(model_path)
    elif "txt" in model_path:
        print("Loading model from TXT format.")
        tokenizer = T5Tokenizer.from_pretrained(model_path)
        model = T5ForConditionalGeneration.from_pretrained(model_path)
    else:
        raise ValueError("Unsupported model format!")
    
    return tokenizer, model

# 모델 경로 설정
model_path = "fine_tuned_model_txt"  # 또는 "fine_tuned_model(json)"
tokenizer, model = load_model(model_path)

def latex_to_readable_text(latex_str):
    """LaTeX 문자열을 사람이 읽기 쉬운 형태로 변환"""
    try:
        expr = parse_latex(latex_str)
        return pretty(expr, use_unicode=False)
    except Exception:
        return latex_str

def solve_problem(problem_text):
    input_ids = tokenizer.encode(f"문제: {problem_text}", return_tensors="pt")
    
    # 모델 사용하여 예측 생성
    outputs = model.generate(
        input_ids, max_length=256, num_beams=4,
        early_stopping=True, no_repeat_ngram_size=2
    )
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # LaTeX를 사람이 읽기 쉬운 형태로 변환
    return latex_to_readable_text(generated_text)

def generate_indefinite_integral():
    coefficients = [random.randint(1, 100) for _ in range(1)]  # 1개의 계수
    powers = [random.randint(1, 20) for _ in range(1)]  # 1개의 차수
    problem = f"∫[{coefficients[0]}*x**{powers[0]}] dx"
    return f"부정적분 문제: {problem}"

def generate_definite_integral():
    coefficients = [random.randint(1, 100) for _ in range(1)]  # 1개의 계수
    powers = [random.randint(1, 20) for _ in range(1)]  # 1개의 차수
    problem = f"∫[{coefficients[0]}*x**{powers[0]}] dx"  # 하한과 상한 없이 간단하게
    return f"정적분 문제: {problem}"

def generate_derivative():
    coefficients = [random.randint(1, 100) for _ in range(1)]  # 1개의 계수
    powers = [random.randint(1, 20) for _ in range(1)]  # 1개의 차수
    problem = f"d/dx [{coefficients[0]}*x**{powers[0]}]"
    return f"미분 문제: {problem}"

def main():
    problem_generators = {
        "1": generate_indefinite_integral,
        "2": generate_definite_integral,
        "3": generate_derivative,
    }

    while True:
        print("\n문제 유형을 선택하세요:")
        print("1: 부정적분 문제")
        print("2: 정적분 문제")
        print("3: 미분 문제")
        print("q: 종료")

        user_input = input("선택: ").strip()

        if user_input.lower() == "q":
            print("프로그램을 종료합니다.")
            break
        elif user_input in problem_generators:
            problem_text = problem_generators[user_input]()
            print("\n선택된 문제:\n", problem_text)
            answer = solve_problem(problem_text)
            print("\n모델의 풀이(자연어):\n", answer)
        else:
            print("잘못된 입력입니다. 다시 선택하세요.")

if __name__ == "__main__":
    main()
