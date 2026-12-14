"""SymPy로 정답이 있는 미분·적분 문제를 만들어 저장합니다.

- data/{유형}.jsonl: 학습·검증용 (계수 절댓값 1~20, 차수 0~10)
  문제(input), 정답(target), 풀이 과정(steps), LaTeX 문제식(latex_input)·정답(latex_target)
- data/ood/{범위}_{유형}.jsonl: 일반화 시험용. 학습 때 한 번도 안 나온 범위
  (ood_coef: 계수 21~50, ood_degree: 차수 11~15 항 포함). 학습에는 절대 쓰지 않음
- data/problem_sheet.md, data/problem_sheet.tex: 유형별 몇 문제를 뽑은 문제지(풀이 포함)

사용법:
    python src/make_dataset.py                       # 유형별 10,000문제 + 일반화 시험 1,000문제씩 + 문제지
    python src/make_dataset.py --count 2000 --ood-count 300 --sheet 10 --seed 1
"""
import argparse
import json
import time
from pathlib import Path

from problems import (DISTRIBUTIONS, NAMES, PROBLEM_TYPES, answer_to_latex, make_problem, new_rng,
                      problem_to_latex, solution_steps, steps_to_latex)


def generate(problem_type, count, rng, dist='in', max_tries_factor=20):
    """중복 없이 정확히 count개를 만들 때까지 반복합니다.
    (예전 코드는 10,000번 시도한 뒤 중복을 버려서 개수가 10,000개보다 적게 나왔음)"""
    seen = {}
    tries = 0
    while len(seen) < count:
        tries += 1
        if tries > count * max_tries_factor:
            raise RuntimeError(f'{problem_type}: 서로 다른 문제를 {count}개 만들 수 없습니다.')
        question, answer = make_problem(problem_type, rng, dist)
        seen.setdefault(question, answer)
    return [
        {
            'type': problem_type,
            'dist': dist,
            'input': q,
            'target': a,
            'steps': solution_steps(q),
            'latex_input': problem_to_latex(q),
            'latex_target': answer_to_latex(a),
        }
        for q, a in seen.items()
    ]


def write_markdown_sheet(path, sheet):
    """GitHub·노션·옵시디언 등에서 바로 수식으로 보이는 마크다운 문제지."""
    lines = ['# 미분·적분 문제지', '']
    for problem_type, rows in sheet.items():
        lines += [f'## {NAMES[problem_type]}', '']
        for i, row in enumerate(rows, 1):
            lines += [f'{i}. ${row["latex_input"]}$', '']
    lines += ['---', '', '## 정답과 풀이', '']
    for problem_type, rows in sheet.items():
        lines += [f'### {NAMES[problem_type]}', '']
        for i, row in enumerate(rows, 1):
            lines += [f'{i}. 정답: ${row["latex_target"]}$', '']
            lines += [f'   - ${step}$' for step in steps_to_latex(row['input'])]
            lines += ['']
    path.write_text('\n'.join(lines), encoding='utf-8')


def write_tex_sheet(path, sheet):
    """PDF로 뽑을 수 있는 LaTeX 문제지 (Overleaf에 올리거나 xelatex으로 컴파일)."""
    out = [
        r'\documentclass[11pt]{article}',
        r'\usepackage{kotex}',
        r'\usepackage{amsmath}',
        r'\usepackage[margin=2.5cm]{geometry}',
        r'\begin{document}',
        r'\section*{미분·적분 문제지}',
    ]
    for problem_type, rows in sheet.items():
        out += [rf'\subsection*{{{NAMES[problem_type]}}}', r'\begin{enumerate}']
        out += [rf'  \item $\displaystyle {row["latex_input"]}$' for row in rows]
        out += [r'\end{enumerate}']
    out += [r'\newpage', r'\section*{정답과 풀이}']
    for problem_type, rows in sheet.items():
        out += [rf'\subsection*{{{NAMES[problem_type]}}}', r'\begin{enumerate}']
        for row in rows:
            out += [rf'  \item 정답: $\displaystyle {row["latex_target"]}$', r'    \begin{itemize}']
            out += [rf'      \item $\displaystyle {step}$' for step in steps_to_latex(row['input'])]
            out += [r'    \end{itemize}']
        out += [r'\end{enumerate}']
    out += [r'\end{document}', '']
    path.write_text('\n'.join(out), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--count', type=int, default=10_000, help='유형별 문제 수')
    parser.add_argument('--ood-count', type=int, default=1_000, help='일반화 시험용 문제 수 (범위·유형별)')
    parser.add_argument('--sheet', type=int, default=5, help='문제지에 넣을 유형별 문제 수 (0이면 안 만듦)')
    parser.add_argument('--out-dir', type=Path, default=Path('data'))
    parser.add_argument('--seed', type=int, default=42, help='같은 값이면 같은 데이터가 나옴')
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = new_rng(args.seed)
    start = time.time()
    sheet = {}
    for problem_type in PROBLEM_TYPES:
        rows = generate(problem_type, args.count, rng)
        path = args.out_dir / f'{problem_type}.jsonl'
        with path.open('w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(f'{path}: {len(rows)}문제')
        sheet[problem_type] = rows[:args.sheet]

    ood_dir = args.out_dir / 'ood'
    ood_dir.mkdir(exist_ok=True)
    for dist in DISTRIBUTIONS:
        if dist == 'in':
            continue
        for problem_type in PROBLEM_TYPES:
            rows = generate(problem_type, args.ood_count, rng, dist)
            path = ood_dir / f'{dist}_{problem_type}.jsonl'
            with path.open('w', encoding='utf-8') as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
            print(f'{path}: {len(rows)}문제')

    if args.sheet > 0:
        write_markdown_sheet(args.out_dir / 'problem_sheet.md', sheet)
        write_tex_sheet(args.out_dir / 'problem_sheet.tex', sheet)
        print(f'문제지: {args.out_dir / "problem_sheet.md"}, {args.out_dir / "problem_sheet.tex"}')
    print(f'총 소요 시간: {time.time() - start:.1f}초')


if __name__ == '__main__':
    main()
