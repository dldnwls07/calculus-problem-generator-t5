"""학습된 모델로 문제를 풀고, SymPy 정답과 비교해 맞았는지 보여 줍니다.

사용법:
    python src/solve.py --model-dir model/fine_tuned_model
    python src/solve.py --dist ood_coef     # 학습 때 안 본 큰 계수(21~50)로 시험
    python src/solve.py --dist ood_degree   # 학습 때 안 본 높은 차수(11~15)로 시험
"""
import argparse
import json
from pathlib import Path

from problems import (DISTRIBUTIONS, PROBLEM_TYPES, answer_to_latex, extract_answer, from_model_text,
                      is_correct, make_problem, new_rng, problem_to_latex, steps_to_latex, to_model_text)

MENU = {'1': 'derivative', '2': 'indefinite', '3': 'definite'}
NAMES = {'derivative': '미분', 'indefinite': '부정적분', 'definite': '정적분'}


def show(label, latex_text):
    """주피터·Colab에서는 수식으로 렌더링하고, 터미널에서는 LaTeX 코드를 출력."""
    try:
        from IPython import get_ipython
        from IPython.display import Math, display
        if get_ipython() is not None:
            print(label)
            display(Math(latex_text))
            return
    except ImportError:
        pass
    print(f'{label} {latex_text}')


assert set(MENU.values()) == set(PROBLEM_TYPES)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model-dir', default='model/fine_tuned_model')
    parser.add_argument('--dist', default='in', choices=sorted(DISTRIBUTIONS),
                        help='in=학습과 같은 범위, ood_coef/ood_degree=학습 때 안 본 범위')
    args = parser.parse_args()

    # train.py가 저장한 학습 형식(풀이 과정 여부, 자릿수 쪼개기 여부)을 그대로 따름
    fmt_path = Path(args.model_dir) / 'format.json'
    fmt = json.loads(fmt_path.read_text(encoding='utf-8')) if fmt_path.exists() else \
        {'steps': False, 'split_digits': False, 'max_target_length': 128}

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir)
    rng = new_rng()

    while True:
        print('\n문제 유형: ' + ', '.join(f'{k}={NAMES[v]}' for k, v in MENU.items()) + ', q=종료')
        choice = input('선택: ').strip().lower()
        if choice == 'q':
            break
        if choice not in MENU:
            print('잘못된 입력입니다.')
            continue

        # 학습 때와 똑같은 형식으로 문제를 만들어 넣음
        # (예전 코드는 "문제: 부정적분 문제: ..."처럼 학습 때 없던 말을 붙여서 넣었음)
        question, answer = make_problem(MENU[choice], rng, dist=args.dist)
        inputs = tokenizer(to_model_text(question, fmt['split_digits']), return_tensors='pt')
        output = model.generate(**inputs, max_new_tokens=fmt['max_target_length'], num_beams=4)
        prediction = from_model_text(tokenizer.decode(output[0], skip_special_tokens=True), fmt['split_digits'])

        print()
        show('문제:', problem_to_latex(question))
        if fmt['steps']:
            print('모델 풀이:', prediction)
        final = extract_answer(prediction)
        show('모델 답:', answer_to_latex(final) or final)  # 수식이 아니면 그대로
        show('정답:', answer_to_latex(answer))
        print('정답 풀이:')
        for line in steps_to_latex(question):
            show('', line)
        print('결과: ' + ('맞음' if is_correct(prediction, answer) else '틀림'))


if __name__ == '__main__':
    main()
