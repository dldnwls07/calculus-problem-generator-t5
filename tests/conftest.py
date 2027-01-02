"""오프라인 테스트 공용 픽스처와 초소형 T5/토크나이저 헬퍼."""
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def build_offline_tokenizer():
    """외부 다운로드 없이 인쇄 가능한 ASCII를 왕복 인코딩하는 문자 단위 토크나이저."""
    from tokenizers import Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    vocab = {'<pad>': 0, '</s>': 1, '<unk>': 2}
    for code in range(32, 127):
        ch = chr(code)
        if ch not in vocab:
            vocab[ch] = len(vocab)

    backend = Tokenizer(WordLevel(vocab=vocab, unk_token='<unk>'))
    backend.pre_tokenizer = pre_tokenizers.Split('', behavior='isolated')
    backend.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token='<pad>',
        eos_token='</s>',
        unk_token='<unk>',
    )


def build_tiny_t5_model(vocab_size):
    """무작위 초기화된 초소형 T5 모델 (네트워크 다운로드 없음)."""
    import torch
    from transformers import T5Config, T5ForConditionalGeneration

    torch.manual_seed(0)
    config = T5Config(
        vocab_size=vocab_size,
        d_model=32,
        d_kv=16,
        d_ff=64,
        num_layers=1,
        num_heads=2,
        decoder_start_token_id=0,
        eos_token_id=1,
        pad_token_id=0,
    )
    return T5ForConditionalGeneration(config)


@pytest.fixture
def offline_tokenizer():
    return build_offline_tokenizer()


@pytest.fixture
def tiny_t5_model(offline_tokenizer):
    return build_tiny_t5_model(len(offline_tokenizer))
