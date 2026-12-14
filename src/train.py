"""make_dataset.py가 만든 문제로 T5를 파인튜닝하고, 따로 떼어 둔 문제로 정답률을 잽니다.

사용법 (GPU 권장, Colab 가능):
    python src/train.py                              # t5-small, data/*.jsonl
    python src/train.py --model-name t5-base --epochs 5
"""
import argparse
import json
import random
from pathlib import Path

from problems import answer_to_latex, is_correct, problem_to_latex


def load_examples(data_dir):
    rows = []
    for path in sorted(Path(data_dir).glob('*.jsonl')):
        with path.open(encoding='utf-8') as f:
            rows += [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise SystemExit(f'{data_dir}에 *.jsonl 파일이 없습니다. 먼저 python src/make_dataset.py 를 실행하세요.')
    return rows


def split(rows, test_ratio, seed):
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    n_test = int(len(rows) * test_ratio)
    return rows[n_test:], rows[:n_test]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--model-name', default='t5-small',
                        help='t5-small(약 6천만 파라미터)로도 충분. 예전에는 t5-large(7억)를 썼음')
    parser.add_argument('--output-dir', default='model/fine_tuned_model')
    parser.add_argument('--epochs', type=float, default=10)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=5e-4, help='T5 파인튜닝에 흔히 쓰는 1e-4~1e-3 범위')
    parser.add_argument('--max-length', type=int, default=128, help='문제는 길어야 62글자라 128토큰이면 넉넉함')
    parser.add_argument('--eval-samples', type=int, default=500, help='정답률을 잴 검증 문제 수')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    # 무거운 라이브러리는 실제로 학습할 때만 불러옴
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)

    set_seed(args.seed)
    train_rows, valid_rows = split(load_examples(args.data_dir), 0.1, args.seed)
    print(f'학습 {len(train_rows)}문제 / 검증 {len(valid_rows)}문제')

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)
    check_tokenizer(tokenizer, train_rows[:200])

    def tokenize(batch):
        # 패딩은 여기서 하지 않고 DataCollator가 배치마다 필요한 만큼만 함 (예전: 항상 256칸 채움)
        enc = tokenizer(batch['input'], max_length=args.max_length, truncation=True)
        enc['labels'] = tokenizer(text_target=batch['target'], max_length=args.max_length,
                                  truncation=True)['input_ids']
        return enc

    columns = ['type', 'input', 'target']
    train_ds = Dataset.from_list(train_rows).map(tokenize, batched=True, remove_columns=columns)
    valid_ds = Dataset.from_list(valid_rows).map(tokenize, batched=True, remove_columns=columns)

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
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f'모델 저장: {args.output_dir}')

    # 손실(loss)만으로는 "실제로 맞혔는지" 알 수 없어서, 검증 문제를 직접 풀려 보고 SymPy로 채점
    report = evaluate_accuracy(model, tokenizer, valid_rows[:args.eval_samples], args)
    Path(args.output_dir, 'accuracy.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                      encoding='utf-8')


def check_tokenizer(tokenizer, rows):
    """토크나이저가 모르는 문자가 있으면 모델이 그 문자를 절대 출력할 수 없으므로 미리 확인."""
    for row in rows:
        for text in (row['input'], row['target']):
            ids = tokenizer(text)['input_ids']
            if tokenizer.unk_token_id in ids or tokenizer.decode(ids, skip_special_tokens=True) != text:
                print(f'경고: 토크나이저가 그대로 복원하지 못하는 문장이 있습니다 -> {text!r}')
                return


def evaluate_accuracy(model, tokenizer, rows, args):
    import torch

    model.eval()
    device = model.device
    correct, total = {}, {}
    samples = []  # 사람이 눈으로 확인할 예시
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        enc = tokenizer([r['input'] for r in batch], return_tensors='pt', padding=True).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_length, num_beams=1)
        for row, pred in zip(batch, tokenizer.batch_decode(out, skip_special_tokens=True)):
            ok = is_correct(pred, row['target'])
            total[row['type']] = total.get(row['type'], 0) + 1
            correct[row['type']] = correct.get(row['type'], 0) + ok
            if len(samples) < 30:
                samples.append((row, pred, ok))

    write_samples(Path(args.output_dir, 'samples.md'), samples)
    report = {t: correct[t] / total[t] for t in total}
    report['overall'] = sum(correct.values()) / sum(total.values())
    for name, acc in report.items():
        print(f'정답률 {name}: {acc:.1%}')
    return report


def write_samples(path, samples):
    """검증 문제 몇 개를 문제·모델 답·정답 표로 저장 (GitHub·노션에서 수식으로 보임)."""
    lines = ['| 문제 | 모델 답 | 정답 | 결과 |', '|---|---|---|---|']
    for row, pred, ok in samples:
        pred_tex = answer_to_latex(pred)
        pred_cell = f'${pred_tex}$' if pred_tex else f'`{pred}`'
        lines.append(f'| ${problem_to_latex(row["input"])}$ | {pred_cell} | '
                     f'${answer_to_latex(row["target"])}$ | {"O" if ok else "X"} |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'예시 저장: {path}')


if __name__ == '__main__':
    main()
