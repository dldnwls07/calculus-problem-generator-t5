"""SymPy로 정답이 있는 미분·적분 문제를 만들어 JSONL로 저장합니다.

사용법:
    python src/make_dataset.py                       # 유형별 10,000문제, data/ 에 저장
    python src/make_dataset.py --count 2000 --seed 1
"""
import argparse
import json
import time
from pathlib import Path

from problems import PROBLEM_TYPES, make_problem, new_rng


def generate(problem_type, count, rng, max_tries_factor=20):
    """중복 없이 정확히 count개를 만들 때까지 반복합니다.
    (예전 코드는 10,000번 시도한 뒤 중복을 버려서 개수가 10,000개보다 적게 나왔음)"""
    seen = {}
    tries = 0
    while len(seen) < count:
        tries += 1
        if tries > count * max_tries_factor:
            raise RuntimeError(f'{problem_type}: 서로 다른 문제를 {count}개 만들 수 없습니다.')
        question, answer = make_problem(problem_type, rng)
        seen.setdefault(question, answer)
    return [{'type': problem_type, 'input': q, 'target': a} for q, a in seen.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--count', type=int, default=10_000, help='유형별 문제 수')
    parser.add_argument('--out-dir', type=Path, default=Path('data'))
    parser.add_argument('--seed', type=int, default=42, help='같은 값이면 같은 데이터가 나옴')
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = new_rng(args.seed)
    start = time.time()
    for problem_type in PROBLEM_TYPES:
        rows = generate(problem_type, args.count, rng)
        path = args.out_dir / f'{problem_type}.jsonl'
        with path.open('w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(f'{path}: {len(rows)}문제')
    print(f'총 소요 시간: {time.time() - start:.1f}초')


if __name__ == '__main__':
    main()
