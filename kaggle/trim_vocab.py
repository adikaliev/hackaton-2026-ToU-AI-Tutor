"""Обрезка словаря модели в файле GGUF: остаются токены, нужные для русского и казахского.

Зачем. У Qwen3.5-0.8B словарь из 248 320 токенов, и таблица токенов служит выходным слоем:
на каждый сгенерированный токен модель умножает скрытое состояние на всю таблицу. Наши
промпты и ответы используют около 4 тысяч токенов, а китайские, корейские, арабские и
прочие строки таблицы не нужны никогда. Без них выходной слой в несколько раз меньше,
генерация на CPU быстрее, а модель не может вставить в ответ слово на чужой письменности.

Что остаётся:
  - служебные токены и 256 однобайтовых (ими кодируется любой текст);
  - все токены, которыми записаны наши промпты и ответы (data/train.csv, data/synth.csv);
  - токены из кириллицы, цифр, знаков препинания, математических знаков и греческих букв;
  - латинские токены не длиннее --latin букв и токены слов из kaggle/keep_words.txt;
  - части, из которых слиянием собирается любой оставленный токен.

Веса не пересчитываются: строки таблицы копируются байт в байт, остальные тензоры — без
изменений. Список слияний токенизатора фильтруется: слияние, результата которого нет в
словаре, удаляется, иначе llama.cpp теряет символы. Для текста из оставленных токенов
токенизация и ответы модели совпадают с исходными; слово с удалённым токеном делится на
более короткие части.

Запуск:
    python kaggle/trim_vocab.py --src model-full.gguf --dst model.gguf --tokenizer <tokenizer.json>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.prompting import SYSTEM, target_text, user_message  # noqa: E402

NORMAL = 1  # tokenizer.ggml.token_type обычного токена
TABLES = ("token_embd.weight", "output.weight")
TEXT_FILES = ("data/train.csv", "data/synth.csv")  # data/check.csv в отбор не входит
ROUND_TO = 32


def byte_decoder() -> dict[str, int]:
    """Обратное отображение байтового BPE (GPT-2): символ в записи токена -> байт."""
    visible = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    chars, extra = visible[:], 0
    for byte in range(256):
        if byte not in visible:
            visible.append(byte)
            chars.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(visible, chars)}


def token_text(token: str, decoder: dict[str, int]) -> str | None:
    """Текст токена или None, если это не целые символы UTF-8."""
    try:
        return bytes(decoder[ch] for ch in token).decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return None


def is_neutral(ch: str) -> bool:
    """Символ, не привязанный к языку: пробел, цифра, знак, греческая буква."""
    code = ord(ch)
    if ch.isspace() or ch.isdigit():
        return True
    if 0x2E80 <= code <= 0x303F or 0xFF00 <= code <= 0xFFEF:  # китайская пунктуация
        return False
    if code < 128:
        return not ch.isalpha()
    return unicodedata.category(ch)[0] in "SPN" or 0x370 <= code <= 0x3FF


def is_cyrillic(ch: str) -> bool:
    return 0x400 <= ord(ch) <= 0x52F


def is_latin(ch: str) -> bool:
    return ch.isascii() and ch.isalpha()


def by_rule(text: str | None, latin_limit: int) -> bool:
    if not text:
        return False
    if any(not (is_neutral(c) or is_cyrillic(c) or is_latin(c)) for c in text):
        return False
    return sum(is_latin(c) for c in text) <= latin_limit


def our_texts() -> list[str]:
    """Промпты и эталонные ответы в том виде, в каком их видит модель."""
    texts = []
    for name in TEXT_FILES:
        with (ROOT / name).open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                texts.append(
                    f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user_message(row)}"
                    f"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{target_text(row)}<|im_end|>")
    return texts


def word_variants(words_file: Path) -> list[str]:
    """Слова из списка в написаниях и окружениях, в которых они встречаются в коде и формулах."""
    out = []
    for line in words_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        for word in line.split():
            for form in {word, word.lower(), word.upper(), word.capitalize()}:
                out += [form, f" {form}", f"\n{form}", f"({form}", f"{form}(", f".{form}", f"{form}.",
                        f"{form})", f"{form}:", f"{form},", f"{form};", f"{form}=", f"={form}",
                        f"[{form}", f"{form}[", f"_{form}", f"{form}_", f"/{form}", f"·{form}"]
    return out


def choose(tokens: list[str], types: list[int], merges: list[str], used: set[int],
           latin_limit: int) -> list[int]:
    """Идентификаторы оставляемых токенов по возрастанию."""
    decoder = byte_decoder()
    index = {tok: i for i, tok in enumerate(tokens)}
    parents = {}
    for merge in merges:
        left, _, right = merge.partition(" ")
        parents[left + right] = (left, right)

    keep = set(used)
    for i, (tok, kind) in enumerate(zip(tokens, types)):
        if kind != NORMAL or len(tok) == 1 or by_rule(token_text(tok, decoder), latin_limit):
            keep.add(i)

    def add_with_parts(i: int) -> None:
        stack = [i]
        while stack:
            j = stack.pop()
            keep.add(j)
            for part in parents.get(tokens[j], ()):
                k = index.get(part)
                if k is not None and k not in keep:
                    stack.append(k)

    for i in list(keep):
        add_with_parts(i)
    # число строк таблицы кратно 32: так работают быстрые ядра llama.cpp; добираем
    # следующими по порядку латинскими токенами (чем меньше номер, тем токен чаще)
    for i, tok in enumerate(tokens):
        if len(keep) % ROUND_TO == 0:
            break
        if i not in keep and by_rule(token_text(tok, decoder), 99):
            add_with_parts(i)
    for i in range(len(tokens)):
        if len(keep) % ROUND_TO == 0:
            break
        keep.add(i)
    return sorted(keep)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="исходный GGUF")
    ap.add_argument("--dst", required=True, help="обрезанный GGUF")
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json исходной модели")
    ap.add_argument("--latin", type=int, default=3, help="сколько латинских букв допускается в токене")
    ap.add_argument("--words", default=str(ROOT / "kaggle" / "keep_words.txt"))
    args = ap.parse_args()

    import gguf
    from tokenizers import Tokenizer

    reader = gguf.GGUFReader(args.src)
    tokens = reader.fields["tokenizer.ggml.tokens"].contents()
    types = reader.fields["tokenizer.ggml.token_type"].contents()
    merges = reader.fields["tokenizer.ggml.merges"].contents()
    n_vocab = len(tokens)

    hf = Tokenizer.from_file(args.tokenizer)
    for i in range(0, hf.get_vocab_size(with_added_tokens=True), 997):  # номера токенов совпадают
        assert hf.id_to_token(i) == tokens[i], f"токен {i}: {hf.id_to_token(i)!r} != {tokens[i]!r}"
    used: set[int] = set()
    for enc in hf.encode_batch(our_texts() + word_variants(Path(args.words)), add_special_tokens=False):
        used.update(enc.ids)

    keep = choose(tokens, types, merges, used, args.latin)
    new_id = {old: new for new, old in enumerate(keep)}
    kept_tokens = {tokens[i] for i in keep}
    kept_merges = []
    for merge in merges:
        left, _, right = merge.partition(" ")
        if left in kept_tokens and right in kept_tokens and left + right in kept_tokens:
            kept_merges.append(merge)

    arch = reader.fields["general.architecture"].contents()
    writer = gguf.GGUFWriter(args.dst, arch=arch, endianess=reader.endianess)
    for field in reader.fields.values():
        if field.name == "general.architecture" or field.name.startswith("GGUF."):
            continue
        kind = field.types[0]
        sub = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
        value = field.contents()
        if field.name == "tokenizer.ggml.merges":
            value = kept_merges
        elif field.name.startswith("tokenizer.") and sub is not None and len(value) == n_vocab:
            value = [value[i] for i in keep]  # токены, их типы, оценки
        elif field.name.startswith("tokenizer.") and field.name.endswith("_token_id"):
            value = new_id[int(value)]
        elif field.name.endswith(".vocab_size"):
            value = len(keep)
        writer.add_key_value(field.name, value, kind, sub_type=sub)

    rows = np.asarray(keep, dtype=np.int64)
    data = []
    for tensor in reader.tensors:
        array = tensor.data
        if tensor.name in TABLES:
            assert array.shape[0] == n_vocab, (tensor.name, array.shape)
            array = np.ascontiguousarray(array[rows])  # строки таблицы, байт в байт
        data.append(array)
        writer.add_tensor_info(tensor.name, array.shape, array.dtype, array.nbytes, tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for array in data:
        writer.write_tensor_data(array)
    writer.close()

    report = {"vocab_before": n_vocab, "vocab_after": len(keep), "merges_before": len(merges),
              "merges_after": len(kept_merges), "tokens_in_our_texts": len(used), "latin_limit": args.latin,
              "size_before_mb": round(Path(args.src).stat().st_size / 1e6, 1),
              "size_after_mb": round(Path(args.dst).stat().st_size / 1e6, 1)}
    Path(args.dst).with_suffix(".trim.json").write_text(
        json.dumps({**report, "kept_ids": keep}, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
