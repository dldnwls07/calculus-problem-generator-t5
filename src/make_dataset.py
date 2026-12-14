import random
from sympy import symbols, diff, integrate
from tqdm import tqdm  # 진행 상황 표시를 위한 라이브러리
import time

# 미분 문제 생성 함수
def generate_differentiation_problem():
    x = symbols('x')  # 변수 x 정의
    a = random.randint(-100, 100)  # 계수 a를 -100에서 100 사이의 랜덤 값으로 설정
    while a == 0:  # 계수 a가 0이 아닌지 확인
        a = random.randint(-100, 100)
    n = random.randint(1, 20)  # 차수 n을 1에서 20 사이의 랜덤 값으로 설정
    expression = a * x**n  # 다항식 생성
    solution = diff(expression, x)  # 다항식의 미분 계산
    return f"d/dx [{expression}]", str(solution)  # 문제와 솔루션 반환

# 적분 문제 생성 함수
def generate_integration_problem():
    x = symbols('x')  # 변수 x 정의
    a = random.randint(-100, 100)  # 계수 a를 -100에서 100 사이의 랜덤 값으로 설정
    while a == 0:  # 계수 a가 0이 아닌지 확인
        a = random.randint(-100, 100)
    n = random.randint(1, 20)  # 차수 n을 1에서 20 사이의 랜덤 값으로 설정
    expression = a * x**n  # 다항식 생성
    solution = integrate(expression, x)  # 다항식의 적분 계산
    return f"∫[{expression}] dx", f"{solution} + C"  # 문제와 솔루션 반환

# 부정적분 문제 생성 함수
def generate_anti_differentiation_problem():
    x = symbols('x')  # 변수 x 정의
    a = random.randint(-100, 100)  # 계수 a를 -100에서 100 사이의 랜덤 값으로 설정
    while a == 0:  # 계수 a가 0이 아닌지 확인
        a = random.randint(-100, 100)
    n = random.randint(1, 20)  # 차수 n을 1에서 20 사이의 랜덤 값으로 설정
    expression = a * x**n  # 다항식 생성
    solution = integrate(expression, x)  # 다항식의 부정적분 계산
    return f"∫[{expression}] dx", f"{solution} + C"  # 문제와 솔루션 반환

# 문제 생성 및 저장 함수 (텍스트 파일 형식)
def generate_and_store_problems_txt(problem_type, count):
    problems = set()  # 중복 방지를 위한 집합
    problem_list = []  # 텍스트 파일 저장을 위한 리스트
    print(f"{problem_type} 문제 생성 시작...")
    
    for _ in tqdm(range(count), desc=f"{problem_type} 문제 생성"):
        if problem_type == "differentiation":
            prompt, solution = generate_differentiation_problem()  # 미분 문제 생성
        elif problem_type == "integration":
            prompt, solution = generate_integration_problem()  # 적분 문제 생성
        elif problem_type == "anti-differentiation":
            prompt, solution = generate_anti_differentiation_problem()  # 부정적분 문제 생성
        else:
            continue  # 인식되지 않는 문제 유형은 건너뜀
        
        # 중복 방지
        if (prompt.strip(), solution.strip()) not in problems:
            problems.add((prompt.strip(), solution.strip()))
            problem_number = len(problems)
            problem_entry = f"문제 {problem_number}: {prompt.strip()}\n풀이: {solution.strip()}\n"
            problem_list.append(problem_entry)
    
    # 텍스트 파일 저장
    try:
        with open(f"{problem_type}_problems.txt", "w", encoding='utf-8') as f:  # 문제 저장할 파일 열기
            f.write("\n".join(problem_list))  # 텍스트 파일 형식으로 저장
        print(f"{problem_type}_problems.txt 파일이 생성되었습니다.")
    except Exception as e:
        print(f"{problem_type} 문제 파일 생성 중 오류 발생: {e}")

# 메인 실행 코드
if __name__ == "__main__":
    problem_types = ["differentiation", "integration", "anti-differentiation"]
    batch_size = 10000  # 생성할 문제 수
    start_time = time.time()
    for problem_type in problem_types:
        generate_and_store_problems_txt(problem_type, batch_size)  # 각 문제 유형에 대해 생성 및 저장
    end_time = time.time()
    print(f"총 소요 시간: {end_time - start_time:.2f}초")