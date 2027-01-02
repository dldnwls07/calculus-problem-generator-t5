"""solve.py 로컬 모델 검증·설정 일치·오프라인 로딩 테스트."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

import problems
import solve
import train

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_missing_model_dir_exits_locally_without_network(tmp_path):
    missing = tmp_path / 'does-not-exist'
    env = {**os.environ, 'HF_HUB_OFFLINE': '1'}
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / 'src' / 'solve.py'), '--model-dir', str(missing)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    combined = result.stdout + result.stderr
    assert '모델 폴더를 찾을 수 없습니다' in combined
    assert 'huggingface.co' not in combined.lower()


def test_validate_model_dir_rejects_invalid_paths(tmp_path):
    file_path = tmp_path / 'not_a_dir.txt'
    file_path.write_text('x', encoding='utf-8')
    empty_dir = tmp_path / 'empty_model'
    empty_dir.mkdir()

    for bad in ('', '   ', file_path, empty_dir):
        with pytest.raises(SystemExit) as exc:
            solve.validate_model_dir(bad)
        assert exc.value.code != 0


def test_load_format_rejects_invalid_schema_and_encoding(tmp_path):
    fmt_dir = tmp_path / 'format.json'
    fmt_dir.mkdir()
    assert solve.load_format(tmp_path)['num_beams'] == problems.DEFAULT_NUM_BEAMS
    fmt_dir.rmdir()

    fmt_file = tmp_path / 'format.json'
    fmt_file.write_bytes(b'\xff\xfe')
    with pytest.raises(SystemExit):
        solve.load_format(tmp_path)

    for raw in (
        '{broken',
        '[]',
        '{"num_beams": 0}',
        '{"num_beams": true}',
        '{"max_target_length": 0}',
        '{"steps": "yes"}',
    ):
        fmt_file.write_text(raw, encoding='utf-8')
        with pytest.raises(SystemExit):
            solve.load_format(tmp_path)


def test_shared_names_and_default_num_beams(tmp_path):
    assert solve.NAMES is problems.NAMES
    assert train.parse_args([]).num_beams == problems.DEFAULT_NUM_BEAMS
    assert solve.load_format(tmp_path)['num_beams'] == problems.DEFAULT_NUM_BEAMS


def test_offline_saved_tiny_t5_loads_with_local_files_only(tmp_path, offline_tokenizer, tiny_t5_model):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tiny_t5_model.save_pretrained(tmp_path)
    offline_tokenizer.save_pretrained(tmp_path)
    (tmp_path / 'format.json').write_text(
        '{"steps": true, "split_digits": true, "max_target_length": 64, "num_beams": 2}',
        encoding='utf-8',
    )

    model_dir = solve.validate_model_dir(tmp_path)
    fmt = solve.load_format(model_dir)
    assert fmt['num_beams'] == 2

    loaded_tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    loaded_model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, local_files_only=True)
    assert loaded_tok.pad_token_id == offline_tokenizer.pad_token_id
    assert loaded_model.config.d_model == tiny_t5_model.config.d_model
