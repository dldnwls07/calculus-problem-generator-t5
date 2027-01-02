"""학습된 모델로 문제를 풀고, SymPy 정답과 비교해 맞았는지 보여 줍니다.

사용법:
    python src/solve.py --model-dir model/fine_tuned_model
    python src/solve.py --dist ood_coef     # 학습 때 안 본 큰 계수(21~50)로 시험
    python src/solve.py --dist ood_degree   # 학습 때 안 본 높은 차수(11~15)로 시험
"""
import argparse
import json
from pathlib import Path

from problems import (DEFAULT_NUM_BEAMS, DISTRIBUTIONS, NAMES, PROBLEM_TYPES, answer_to_latex,
                      extract_answer, from_model_text, is_correct, make_problem, new_rng,
                      problem_to_latex, steps_to_latex, to_model_text)

MENU = {'1': 'derivative', '2': 'indefinite', '3': 'definite'}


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


def validate_model_dir(model_dir):
    """로컬 모델 폴더 존재 여부와 기본 구성을 확인해 허브 조회로 넘어가지 않게 합니다."""
    if not isinstance(model_dir, (str, Path)) or not str(model_dir).strip():
        raise SystemExit('오류: --model-dir 경로가 비어 있습니다. 학습된 로컬 모델 폴더를 지정해 주세요.')
    path = Path(model_dir)
    if not path.exists():
        raise SystemExit(
            f'오류: 모델 폴더를 찾을 수 없습니다: {path}\n'
            '먼저 python src/train.py 로 모델을 학습하거나, --model-dir 로 학습된 로컬 모델 폴더를 지정해 주세요.'
        )
    if not path.is_dir():
        raise SystemExit(
            f'오류: --model-dir 경로가 폴더가 아닙니다: {path}\n'
            '학습된 모델이 저장된 로컬 폴더를 지정해 주세요.'
        )
    if not (path / 'config.json').is_file():
        raise SystemExit(
            f'오류: 모델 폴더에 config.json이 없어 학습된 모델이 아닙니다: {path}\n'
            '먼저 python src/train.py 로 모델을 학습해 주세요.'
        )
    return path


def load_format(model_dir):
    """모델 폴더의 format.json을 읽어 검증한 뒤 기본 설정과 병합해 돌려줍니다."""
    defaults = {
        'steps': False,
        'split_digits': False,
        'max_target_length': 128,
        'num_beams': DEFAULT_NUM_BEAMS,
    }
    fmt_path = Path(model_dir) / 'format.json'
    if not fmt_path.is_file():
        return defaults
    try:
        loaded = json.loads(fmt_path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f'오류: format.json을 읽을 수 없습니다: {fmt_path}\n({exc})')
    if not isinstance(loaded, dict):
        raise SystemExit(f'오류: format.json 형식이 올바르지 않습니다(JSON 객체 필요): {fmt_path}')
    for key in ('steps', 'split_digits'):
        if key in loaded and not isinstance(loaded[key], bool):
            raise SystemExit(f'오류: format.json의 {key} 값은 불리언이어야 합니다: {fmt_path}')
    for key in ('max_target_length', 'num_beams'):
        if key in loaded:
            value = loaded[key]
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise SystemExit(f'오류: format.json의 {key} 값은 1 이상의 정수여야 합니다: {fmt_path}')
    defaults.update(loaded)
    return defaults


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model-dir', default='model/fine_tuned_model')
    parser.add_argument('--dist', default='in', choices=sorted(DISTRIBUTIONS),
                        help='in=학습과 같은 범위, ood_coef/ood_degree=학습 때 안 본 범위')
    parser.add_argument('--num-beams', type=int, default=None,
                        help=f'생성 빔 수 (미지정 시 format.json 또는 기본값 {DEFAULT_NUM_BEAMS})')
    args = parser.parse_args(argv)
    if args.num_beams is not None and args.num_beams < 1:
        parser.error('--num-beams는 1 이상이어야 합니다.')
    return args


def main():
    args = parse_args()
    model_dir = validate_model_dir(args.model_dir)

    # train.py가 저장한 학습 형식(풀이 과정 여부, 자릿수 쪼개기 여부, 빔 수)을 그대로 따름
    fmt = load_format(model_dir)
    num_beams = args.num_beams if args.num_beams is not None else fmt.get('num_beams', DEFAULT_NUM_BEAMS)

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, local_files_only=True)
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f'오류: 로컬 모델 폴더에서 모델 또는 토크나이저를 불러올 수 없습니다: {model_dir}\n({exc})'
        )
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
        output = model.generate(**inputs, max_new_tokens=fmt['max_target_length'], num_beams=num_beams)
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
        print('결과: ' + ('맞음' if is_correct(prediction, answer, problem_type=MENU[choice]) else '틀림'))


if __name__ == '__main__':
    main()
