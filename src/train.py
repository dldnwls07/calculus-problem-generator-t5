"""make_dataset.py가 만든 문제로 T5를 파인튜닝하고, 정답률을 두 가지로 잽니다.

1. 검증 정답률: 학습과 같은 범위(계수 1~20, 차수 0~10)지만 학습 때 안 본 문제
2. 일반화 정답률: 학습 때 한 번도 안 나온 범위(계수 21~50 / 차수 11~15)의 문제
   → 이 값이 높아야 모델이 "외운" 게 아니라 미분·적분 규칙을 "배운" 것

사용법 (GPU 권장, Colab 가능):
    python src/train.py                                  # 풀이 과정 + 자릿수 쪼개기 (기본)
    python src/train.py --no-steps --no-split-digits     # 예전처럼 정답만 학습 (비교 실험용)
    python src/train.py --model-name t5-base --epochs 5
"""
import argparse
import json
import random
from pathlib import Path

from problems import (DEFAULT_NUM_BEAMS, PROBLEM_TYPES, answer_to_latex, from_model_text,
                      is_correct, problem_to_latex, to_model_text)


def read_jsonl(paths):
    rows = []
    for path in paths:
        with path.open(encoding='utf-8') as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def load_examples(data_dir):
    rows = read_jsonl(sorted(Path(data_dir).glob('*.jsonl')))  # ood/ 폴더는 포함하지 않음
    if not rows:
        raise SystemExit(f'{data_dir}에 *.jsonl 파일이 없습니다. 먼저 python src/make_dataset.py 를 실행하세요.')
    return rows


def stratified_sample(rows, limit=None, seed=42):
    """유형별 버킷을 고정 시드로 섞고 라운드 로빈으로 배치해 앞쪽 슬라이스도 균형을 맞춥니다."""
    if limit is not None and limit < 0:
        raise ValueError('limit은 0 이상이어야 합니다.')
    buckets = {}
    for row in rows:
        buckets.setdefault(row['type'], []).append(row)
    ordered_types = [t for t in PROBLEM_TYPES if t in buckets] + sorted(set(buckets) - set(PROBLEM_TYPES))
    rng = random.Random(seed)
    shuffled = []
    for problem_type in ordered_types:
        items = buckets[problem_type][:]
        rng.shuffle(items)
        shuffled.append(items)

    balanced = []
    idx = 0
    while True:
        added = False
        for items in shuffled:
            if idx < len(items):
                balanced.append(items[idx])
                added = True
        if not added:
            break
        idx += 1
    return balanced[:limit] if limit is not None else balanced


def load_ood(data_dir, seed=42, eval_samples=None):
    """일반화 시험 문제를 범위별로 묶고 고정 시드로 유형 균형을 맞춰 돌려줍니다."""
    raw_groups = {}
    for row in read_jsonl(sorted(Path(data_dir, 'ood').glob('*.jsonl'))):
        raw_groups.setdefault(row['dist'], []).append(row)
    return {
        dist: stratified_sample(raw_groups[dist], limit=eval_samples, seed=f'{seed}:{dist}')
        for dist in sorted(raw_groups)
    }


def split(rows, test_ratio, seed):
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    n_test = int(len(rows) * test_ratio)
    return rows[n_test:], rows[:n_test]


def model_source(row, fmt):
    return to_model_text(row['input'], fmt['split_digits'])


def model_target(row, fmt):
    return to_model_text(row['steps'] if fmt['steps'] else row['target'], fmt['split_digits'])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--model-name', default='t5-small',
                        help='t5-small(약 6천만 파라미터)로 시작. 예전에는 t5-large(7억)를 썼음')
    parser.add_argument('--output-dir', default='model/fine_tuned_model')
    parser.add_argument('--steps', action=argparse.BooleanOptionalAction, default=True,
                        help='정답만이 아니라 항별 풀이 과정까지 학습 (끄려면 --no-steps)')
    parser.add_argument('--split-digits', action=argparse.BooleanOptionalAction, default=True,
                        help='숫자를 자릿수로 쪼개서 학습 (끄려면 --no-split-digits)')
    parser.add_argument('--epochs', type=float, default=10)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=5e-4, help='T5 파인튜닝에 흔히 쓰는 1e-4~1e-3 범위')
    parser.add_argument('--max-source-length', type=int, default=96)
    parser.add_argument('--max-target-length', type=int, default=None,
                        help='기본값: 풀이 과정 학습이면 320, 정답만이면 128')
    parser.add_argument('--eval-samples', type=int, default=500, help='세트마다 정답률을 잴 문제 수')
    parser.add_argument('--num-beams', type=int, default=DEFAULT_NUM_BEAMS,
                        help=f'생성 빔 수 (기본값: {DEFAULT_NUM_BEAMS})')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)
    if args.num_beams < 1:
        parser.error('--num-beams는 1 이상이어야 합니다.')
    if args.eval_samples < 0:
        parser.error('--eval-samples는 0 이상이어야 합니다.')
    if args.max_target_length is None:
        args.max_target_length = 320 if args.steps else 128
    return args


def main():
    args = parse_args()
    fmt = {'steps': args.steps, 'split_digits': args.split_digits}
    print(f'학습 형식: 풀이 과정 {"O" if fmt["steps"] else "X"}, 자릿수 쪼개기 {"O" if fmt["split_digits"] else "X"}')

    # 무거운 라이브러리는 실제로 학습할 때만 불러옴
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)

    set_seed(args.seed)
    train_rows, valid_rows = split(load_examples(args.data_dir), 0.1, args.seed)
    ood_groups = load_ood(args.data_dir, seed=args.seed)
    print(f'학습 {len(train_rows)}문제 / 검증 {len(valid_rows)}문제 / '
          f'일반화 시험 {", ".join(f"{k} {len(v)}" for k, v in ood_groups.items()) or "없음"}')

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)
    all_rows = train_rows + valid_rows + [r for rows in ood_groups.values() for r in rows]
    check_tokenizer(tokenizer, all_rows, fmt, args)

    def tokenize(batch):
        rows = [dict(zip(batch, values)) for values in zip(*batch.values())]
        # 패딩은 여기서 하지 않고 DataCollator가 배치마다 필요한 만큼만 함 (예전: 항상 256칸 채움)
        enc = tokenizer([model_source(r, fmt) for r in rows],
                        max_length=args.max_source_length, truncation=True)
        enc['labels'] = tokenizer(text_target=[model_target(r, fmt) for r in rows],
                                  max_length=args.max_target_length, truncation=True)['input_ids']
        return enc

    def to_dataset(rows):
        ds = Dataset.from_list(rows)
        return ds.map(tokenize, batched=True, remove_columns=ds.column_names)

    train_ds, valid_ds = to_dataset(train_rows), to_dataset(valid_rows)

    # 라벨 패딩을 -100으로 채워 손실 계산에서 빼 줌
    # (예전 코드는 패딩 토큰까지 정답으로 학습해서 "빈칸 맞히기"에 학습량을 낭비했음)
    collator = DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100)

    use_cuda = torch.cuda.is_available()
    training_args = Seq2SeqTrainingArguments(
        output_dir='results',
        eval_strategy='epoch',
        save_strategy='epoch',
        logging_strategy='epoch',
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model='eval_loss',
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        fp16=False,  # T5는 fp16에서 값이 넘쳐 손실이 nan이 되기 쉬움
        bf16=use_cuda and torch.cuda.is_bf16_supported(),
        report_to='none',
        seed=args.seed,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=collator,
        processing_class=tokenizer,
    )
    trainer.train()

    out_dir = Path(args.output_dir)
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)
    # solve.py가 같은 형식으로 문제를 넣고 답을 읽도록 학습 형식을 같이 저장
    (out_dir / 'format.json').write_text(
        json.dumps({**fmt, 'max_target_length': args.max_target_length, 'num_beams': args.num_beams}),
        encoding='utf-8',
    )
    print(f'모델 저장: {out_dir}')

    # 손실(loss)만으로는 "실제로 맞혔는지" 알 수 없어서, 문제를 직접 풀려 보고 안전한 파서로 채점
    eval_sets = {'in': stratified_sample(valid_rows, limit=args.eval_samples, seed=args.seed)}
    eval_sets.update({name: rows[:args.eval_samples] for name, rows in ood_groups.items()})
    report, samples = {}, []
    for name, rows in eval_sets.items():
        report[name], set_samples = evaluate_accuracy(model, tokenizer, rows, fmt, args)
        samples += [(name, *s) for s in set_samples[:10]]
    print_report(report)
    (out_dir / 'accuracy.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    write_samples(out_dir / 'samples.md', samples)


def check_tokenizer(tokenizer, rows, fmt, args, batch_size=1000):
    """전체 문제의 토큰화 가능 여부와 입력·정답 길이 제한 초과 여부를 확인합니다."""
    max_source_tokens = 0
    max_target_tokens = 0
    source_overflow = 0
    target_overflow = 0
    unk_count = 0
    first_unk = None
    unk_id = tokenizer.unk_token_id

    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        sources = [model_source(r, fmt) for r in batch]
        targets = [model_target(r, fmt) for r in batch]
        source_ids_list = tokenizer(sources, add_special_tokens=True, truncation=False)['input_ids']
        target_ids_list = tokenizer(text_target=targets, add_special_tokens=True, truncation=False)['input_ids']

        for text, ids in zip(sources, source_ids_list):
            length = len(ids)
            max_source_tokens = max(max_source_tokens, length)
            if length > args.max_source_length:
                source_overflow += 1
            if unk_id is not None and unk_id in ids:
                unk_count += 1
                if first_unk is None:
                    first_unk = text

        for text, ids in zip(targets, target_ids_list):
            length = len(ids)
            max_target_tokens = max(max_target_tokens, length)
            if length > args.max_target_length:
                target_overflow += 1
            if unk_id is not None and unk_id in ids:
                unk_count += 1
                if first_unk is None:
                    first_unk = text

    summary = {
        'checked': len(rows),
        'max_source_tokens': max_source_tokens,
        'max_target_tokens': max_target_tokens,
        'source_overflow': source_overflow,
        'target_overflow': target_overflow,
        'unk_count': unk_count,
    }
    print(
        f'토큰 길이 확인({summary["checked"]}개): '
        f'입력 최대 {max_source_tokens}/{args.max_source_length}토큰, '
        f'정답 최대 {max_target_tokens}/{args.max_target_length}토큰'
    )
    if unk_count:
        print(f'경고: 토크나이저가 모르는 문자가 {unk_count}건 있습니다 -> {first_unk!r}')
    if source_overflow:
        print(f'경고: 입력 최대 길이({args.max_source_length})를 초과한 문장이 {source_overflow}건 있습니다.')
    if target_overflow:
        print(f'경고: 정답 최대 길이({args.max_target_length})를 초과한 문장이 {target_overflow}건 있습니다.')
    return summary


def evaluate_accuracy(model, tokenizer, rows, fmt, args):
    import torch

    model.eval()
    num_beams = getattr(args, 'num_beams', DEFAULT_NUM_BEAMS)
    correct, total, samples = {}, {}, []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        enc = tokenizer([model_source(r, fmt) for r in batch], return_tensors='pt', padding=True,
                        truncation=True, max_length=args.max_source_length).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_target_length, num_beams=num_beams)
        for row, raw in zip(batch, tokenizer.batch_decode(out, skip_special_tokens=True)):
            pred = from_model_text(raw, fmt['split_digits'])
            ok = is_correct(pred, row['target'], problem_type=row['type'])
            total[row['type']] = total.get(row['type'], 0) + 1
            correct[row['type']] = correct.get(row['type'], 0) + int(ok)
            samples.append((row, pred, ok))

    ordered_types = [t for t in PROBLEM_TYPES if t in total] + sorted(set(total) - set(PROBLEM_TYPES))
    total_count = sum(total.values())
    correct_count = sum(correct.values())
    report = {t: correct[t] / total[t] for t in ordered_types}
    report['overall'] = correct_count / max(total_count, 1)
    report['counts'] = {
        **{t: {'correct': correct[t], 'total': total[t]} for t in ordered_types},
        'overall': {'correct': correct_count, 'total': total_count},
    }
    return report, samples


def print_report(report):
    names = {'in': '검증 (학습과 같은 범위)', 'ood_coef': '일반화: 처음 보는 계수 21~50',
             'ood_degree': '일반화: 처음 보는 차수 11~15'}
    for name, scores in report.items():
        counts = scores.get('counts', {})
        detail_parts = []
        for problem_type, value in scores.items():
            if problem_type in ('overall', 'counts'):
                continue
            count = counts.get(problem_type)
            if count:
                detail_parts.append(f'{problem_type} {value:.1%} [{count["correct"]}/{count["total"]}]')
            else:
                detail_parts.append(f'{problem_type} {value:.1%}')
        overall_counts = counts.get('overall')
        overall_text = f'{scores["overall"]:.1%}'
        if overall_counts:
            overall_text += f' [{overall_counts["correct"]}/{overall_counts["total"]}]'
        print(f'{names.get(name, name)}: {overall_text}  ({", ".join(detail_parts)})')


def write_samples(path, samples):
    """문제·모델 답·정답 표를 저장 (GitHub·노션에서 수식으로 보임)."""
    lines = ['| 세트 | 문제 | 모델 답 | 정답 | 결과 |', '|---|---|---|---|---|']
    for name, row, pred, ok in samples:
        pred_tex = answer_to_latex(pred)
        pred_cell = f'${pred_tex}$' if pred_tex else f'`{pred[-60:]}`'
        lines.append(f'| {name} | ${problem_to_latex(row["input"])}$ | {pred_cell} | '
                     f'${answer_to_latex(row["target"])}$ | {"O" if ok else "X"} |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'예시 저장: {path}')


if __name__ == '__main__':
    main()
