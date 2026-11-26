import math

import pytest

from memory_system.lexical import BM25Index


def test_bm25_matches_manual_formula():
    index = BM25Index({'a': 'cat cat dog', 'b': 'dog'}, k1=1.2, b=0.75)
    actual = dict(index.search('cat'))['a']
    expected = math.log(1 + (2 - 1 + .5)/(1 + .5)) * (2 * 2.2)/(2 + 1.2 * (.25 + .75 * 3/2))
    assert actual == pytest.approx(expected)


def test_bm25_allowed_partition_statistics():
    own = {'a': 'exact CS101', 'b': 'long irrelevant text'}
    combined = dict(own, foreign='exact exact exact')
    assert BM25Index(own).search('exact') == BM25Index(combined).search('exact', allowed=set(own))


def test_bm25_chinese_and_empty_cases():
    index = BM25Index({'a': '我的课程是分布式系统CS101', 'b': '我的课程是算法设计CS202'})
    assert index.search('分布式系统CS101')[0][0] == 'a'
    assert index.search('CS202')[0][0] == 'b'
    assert index.search('', count=10) == []
    assert index.search('课程', allowed=set()) == []
    assert index.search('课程', count=0) == []
    with pytest.raises(ValueError):
        BM25Index({}, k1=0)


def test_token_counter_disables_persisted_truncation(tmp_path):
    tokenizers = pytest.importorskip('tokenizers')
    from memory_system.tokenization import HuggingFaceTokenizer
    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel({'[UNK]':0,'a':1,'b':2},unk_token='[UNK]'))
    raw.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    raw.enable_truncation(max_length=2)
    raw.save(str(tmp_path / 'tokenizer.json'))
    tokenizer = HuggingFaceTokenizer(tmp_path)
    assert tokenizer.encode('a b a b') == [1,2,1,2]
    assert len(tokenizer.sha256) == 64


def test_lsh_numpy_and_stdlib_equivalence():
    pytest.importorskip('numpy')
    from memory_system.vector import HashEmbedding, LSHIndex
    encoder = HashEmbedding(dimensions=48)
    vectors = {str(i): encoder.encode(f'学生{i}的项目是长期记忆系统课程{i%7}') for i in range(80)}
    reference = LSHIndex(vectors, use_numpy=False)
    accelerated = LSHIndex(vectors, use_numpy=True)
    assert reference.buckets == accelerated.buckets
    for query in ('学生7的课程', '长期记忆项目', '完全不同的食物'):
        vector = encoder.encode(query)
        for fallback in (False, True):
            allowed = {str(i) for i in range(0,80,2)}
            expected, _ = reference.search(vector, allowed, count=17, exact_fallback=fallback)
            actual, diagnostics = accelerated.search(vector, allowed, count=17, exact_fallback=fallback)
            assert [key for key,_ in actual] == [key for key,_ in expected]
            assert [score for _,score in actual] == pytest.approx([score for _,score in expected],abs=1e-12)
            assert diagnostics['backend'] == 'numpy_float64'
