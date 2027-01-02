"""일반화 평가 균형 샘플링·토큰 길이 검사·초소형 T5 오프라인 스모크 테스트."""
import json
from collections import Counter

import pytest

import problems
import train


def _write_ood_fixture(base_dir, counts_by_type):
    ood_dir = base_dir / 'ood'
    ood_dir.mkdir()
    rng = problems.new_rng(11)
    for dist in ('ood_coef', 'ood_degree'):
        for problem_type in problems.PROBLEM_TYPES:
            rows = []
            for _ in range(counts_by_type[problem_type]):
                question, answer = problems.make_problem(problem_type, rng, dist)
                rows.append({
                    'type': problem_type,
                    'dist': dist,
                    'input': question,
                    'target': answer,
                    'steps': problems.solution_steps(question),
                })
            (ood_dir / f'{dist}_{problem_type}.jsonl').write_text(
                '\n'.join(json.dumps(r) for r in rows),
                encoding='utf-8',
            )


def test_load_ood_is_balanced_and_deterministic(tmp_path):
    _write_ood_fixture(tmp_path, {t: 20 for t in problems.PROBLEM_TYPES})
    first = train.load_ood(tmp_path, seed=42)
    second = train.load_ood(tmp_path, seed=42)
    other = train.load_ood(tmp_path, seed=99)
    limited_15 = train.load_ood(tmp_path, seed=42, eval_samples=15)
    limited_10 = train.load_ood(tmp_path, seed=42, eval_samples=10)

    assert first == second
    for dist in ('ood_coef', 'ood_degree'):
        assert limited_15[dist] == first[dist][:15]
        assert limited_10[dist] == first[dist][:10]
        c15 = Counter(r['type'] for r in limited_15[dist])
        c10 = Counter(r['type'] for r in limited_10[dist])
        assert c15 == {'derivative': 5, 'indefinite': 5, 'definite': 5}
        assert max(c10.values()) - min(c10.values()) <= 1
        assert [r['input'] for r in first[dist]] != [r['input'] for r in other[dist]]
        assert Counter(r['type'] for r in other[dist][:15]) == {'derivative': 5, 'indefinite': 5, 'definite': 5}


def test_load_ood_handles_imbalanced_buckets(tmp_path):
    _write_ood_fixture(tmp_path, {'derivative': 2, 'indefinite': 10, 'definite': 10})
    sampled = train.load_ood(tmp_path, seed=42, eval_samples=12)
    for dist in ('ood_coef', 'ood_degree'):
        counts = Counter(r['type'] for r in sampled[dist])
        assert len(sampled[dist]) == 12
        assert counts == {'derivative': 2, 'indefinite': 5, 'definite': 5}


def test_check_tokenizer_scans_all_rows_and_both_limits(offline_tokenizer):
    fmt = {'steps': True, 'split_digits': False}
    args = train.parse_args([])
    rows = [
        {'input': 'derivative: 3*x', 'target': '3', 'steps': 'd(3*x) = 3 ; answer: 3'}
        for _ in range(250)
    ]
    rows[240]['input'] = 'derivative: ' + ' + '.join(['1*x'] * 40)
    rows[245]['steps'] = ' ; '.join(['d(1*x) = 1'] * 40)
    rows[248]['input'] = '∫[3*x] dx'

    summary = train.check_tokenizer(offline_tokenizer, rows, fmt, args, batch_size=64)
    assert summary['checked'] == 250
    assert summary['source_overflow'] == 1
    assert summary['target_overflow'] == 1
    assert summary['unk_count'] == 1


def test_train_parse_args_validates_bounds():
    with pytest.raises(SystemExit):
        train.parse_args(['--num-beams', '0'])
    with pytest.raises(SystemExit):
        train.parse_args(['--eval-samples', '-1'])


def test_offline_tokenizer_round_trips_ascii_calculus(offline_tokenizer):
    sample = 'definite integral: -1 2*x**1 0 from -3 to 2 ; answer: 3/2*x**2 + C'
    encoded = offline_tokenizer.encode(sample, add_special_tokens=True)
    decoded = offline_tokenizer.decode(encoded, skip_special_tokens=True)
    assert decoded == sample


def test_tiny_t5_training_args_and_accuracy_report(tmp_path, offline_tokenizer, tiny_t5_model, capsys):
    from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments

    fmt = {'steps': True, 'split_digits': True}
    args = train.parse_args(['--batch-size', '4', '--max-target-length', '24', '--num-beams', '1'])

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(tmp_path / 'results'),
        eval_strategy='epoch',
        save_strategy='epoch',
        logging_strategy='epoch',
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model='eval_loss',
        fp16=False,
        report_to='none',
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        num_train_epochs=1,
    )
    collator = DataCollatorForSeq2Seq(offline_tokenizer, model=tiny_t5_model, label_pad_token_id=-100)
    batch = collator([
        {'input_ids': [3, 4, 1], 'labels': [5, 1]},
        {'input_ids': [3, 1], 'labels': [5, 6, 7, 1]},
    ])
    assert int(batch['labels'][0, -1]) == -100

    tiny_eval = [{'input_ids': [3, 4, 1], 'labels': [5, 1]}]
    trainer = Seq2SeqTrainer(
        model=tiny_t5_model,
        args=training_args,
        eval_dataset=tiny_eval,
        data_collator=collator,
        processing_class=offline_tokenizer,
    )
    assert trainer.args.load_best_model_at_end is True
    assert trainer.args.eval_strategy.value == 'epoch'
    assert trainer.args.save_strategy.value == 'epoch'

    rng = problems.new_rng(7)
    rows = []
    for problem_type in problems.PROBLEM_TYPES:
        for _ in range(4):
            question, answer = problems.make_problem(problem_type, rng, 'ood_coef')
            rows.append({
                'type': problem_type,
                'dist': 'ood_coef',
                'input': question,
                'target': answer,
                'steps': problems.solution_steps(question),
            })

    report, samples = train.evaluate_accuracy(tiny_t5_model, offline_tokenizer, rows, fmt, args)
    assert len(samples) == 12
    assert set(problems.PROBLEM_TYPES) <= set(report)
    assert 'overall' in report and 'counts' in report
    assert report['counts']['overall']['total'] == 12
    for problem_type in problems.PROBLEM_TYPES:
        assert report['counts'][problem_type]['total'] == 4
        assert 0 <= report['counts'][problem_type]['correct'] <= 4
    assert (
        sum(report['counts'][t]['correct'] for t in problems.PROBLEM_TYPES)
        == report['counts']['overall']['correct']
    )

    train.print_report({'ood_coef': report})
    output = capsys.readouterr().out
    assert f'[{report["counts"]["overall"]["correct"]}/12]' in output
    for problem_type in problems.PROBLEM_TYPES:
        assert f'[{report["counts"][problem_type]["correct"]}/4]' in output

    samples_path = tmp_path / 'samples.md'
    train.write_samples(samples_path, [('ood_coef', *s) for s in samples[:3]])
    lines = samples_path.read_text(encoding='utf-8').splitlines()
    assert lines[0] == '| 세트 | 문제 | 모델 답 | 정답 | 결과 |'
    assert lines[1] == '|---|---|---|---|---|'
    assert len(lines) == 5
    for row_line in lines[2:]:
        assert row_line.endswith('| O |') or row_line.endswith('| X |')
