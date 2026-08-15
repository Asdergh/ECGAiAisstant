from typing import Any, List, Union
import json
import os
import re
import tempfile
import shutil

from tokenizers import Tokenizer as HFTokenizer
from tokenizers.models import BPE, WordPiece, Unigram
from tokenizers.trainers import BpeTrainer, WordPieceTrainer, UnigramTrainer
from tokenizers.pre_tokenizers import Whitespace

import sentencepiece as spm
import pymorphy3


NestedText = Union[str, List[Any]]


class Tokenizer:
    def __init__(self, method: str = "bpe", vocab_size: int = 32000, **kwargs):
        """
        Инициализация выбранного токенизатора.

        method:
            bpe
            wordpiece
            sentencepiece
            unigram
            morphological

        vocab_size:
            Размер словаря.

        kwargs:
            corpus - необязательный корпус для обучения сразу при создании.
        """

        self.method = method.lower()
        self.vocab_size = vocab_size

        self.tokenizer = None
        self.sp_model = None

        self.token_to_id = {}
        self.id_to_token = {}

        self.sp_model_file = None

        corpus = kwargs.get("corpus")

        if self.method not in [
            "bpe",
            "wordpiece",
            "sentencepiece",
            "unigram",
            "morphological",
        ]:
            raise ValueError(
                "Поддерживаются методы: "
                "'bpe', 'wordpiece', 'sentencepiece', 'unigram', 'morphological'"
            )

        if corpus is not None:
            self.train(corpus)

    def __call__(self, text: str) -> List[int]:
        """
        Токенизация текста в ID.
        """

        if self.method == "sentencepiece":
            if self.sp_model is None:
                raise RuntimeError("SentencePiece ещё не обучен или не загружен")

            return self.sp_model.encode(text, out_type=int)

        if self.method == "morphological":
            if not self.token_to_id:
                raise RuntimeError("Morphological tokenizer ещё не обучен или не загружен")

            return self._encode_morphological(text)

        if self.tokenizer is None:
            raise RuntimeError("Токенизатор ещё не обучен или не загружен")

        return self.tokenizer.encode(text).ids

    def decode(self, ids: List[int]) -> str:
        """
        Декодирование ID обратно в текст.
        """

        if self.method == "sentencepiece":
            if self.sp_model is None:
                raise RuntimeError("SentencePiece ещё не обучен или не загружен")

            return self.sp_model.decode(ids)

        if self.method == "morphological":
            if not self.id_to_token:
                raise RuntimeError("Morphological tokenizer ещё не обучен или не загружен")

            return self._decode_morphological(ids)

        if self.tokenizer is None:
            raise RuntimeError("Токенизатор ещё не обучен или не загружен")

        return self.tokenizer.decode(ids)

    def train(self, corpus: NestedText) -> None:
        """
        Обучение токенизатора на корпусе.
        """

        if self.method == "bpe":
            self._train_bpe(corpus)

        elif self.method == "wordpiece":
            self._train_wordpiece(corpus)

        elif self.method == "unigram":
            self._train_unigram(corpus)

        elif self.method == "sentencepiece":
            self._train_sentencepiece(corpus)

        elif self.method == "morphological":
            self._train_morphological(corpus)

        else:
            raise ValueError(f"Неизвестный метод токенизации: {self.method}")

    def save(self, path: str) -> None:
        """
        Сохранение обученного токенизатора.

        path:
            Путь без расширения или путь к папке/файлу.
        """

        if self.method in ["bpe", "wordpiece", "unigram"]:
            if self.tokenizer is None:
                raise RuntimeError("Нельзя сохранить: токенизатор ещё не обучен")

            save_path = self._ensure_json_path(path)
            self.tokenizer.save(save_path)

        elif self.method == "sentencepiece":
            if self.sp_model_file is None:
                raise RuntimeError("Нельзя сохранить: SentencePiece ещё не обучен")

            save_path = self._ensure_model_path(path)
            shutil.copyfile(self.sp_model_file, save_path)

        elif self.method == "morphological":
            if not self.token_to_id:
                raise RuntimeError("Нельзя сохранить: morphological tokenizer ещё не обучен")

            save_path = self._ensure_json_path(path)

            data = {
                "method": self.method,
                "vocab_size": self.vocab_size,
                "token_to_id": self.token_to_id,
                "id_to_token": self.id_to_token,
            }

            with open(save_path, "w", encoding="utf-8") as file:
                json.dump(data, file, ensure_ascii=False, indent=4)

        else:
            raise ValueError(f"Неизвестный метод токенизации: {self.method}")

    def load(self, path: str) -> None:
        """
        Загрузка сохраненного токенизатора.
        """

        if self.method in ["bpe", "wordpiece", "unigram"]:
            load_path = self._ensure_json_path(path)
            self.tokenizer = HFTokenizer.from_file(load_path)

        elif self.method == "sentencepiece":
            load_path = self._ensure_model_path(path)

            self.sp_model = spm.SentencePieceProcessor()
            self.sp_model.load(load_path)
            self.sp_model_file = load_path

        elif self.method == "morphological":
            load_path = self._ensure_json_path(path)

            with open(load_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            self.token_to_id = data["token_to_id"]

            self.id_to_token = {
                int(token_id): token
                for token_id, token in data["id_to_token"].items()
            }

            self.vocab_size = data.get("vocab_size", len(self.token_to_id))

        else:
            raise ValueError(f"Неизвестный метод токенизации: {self.method}")

    def _flatten_corpus(self, corpus: NestedText) -> List[str]:
        """
        Превращает вложенный корпус в простой список строк.
        """

        result = []

        def walk(item):
            if isinstance(item, str):
                result.append(item)
            elif isinstance(item, list):
                for child in item:
                    walk(child)
            else:
                raise TypeError("Корпус должен содержать только строки или списки")

        walk(corpus)
        return result

    def _ensure_json_path(self, path: str) -> str:
        """
        Добавляет расширение .json, если его нет.
        """

        if path.endswith(".json"):
            return path

        return path + ".json"

    def _ensure_model_path(self, path: str) -> str:
        """
        Добавляет расширение .model, если его нет.
        """

        if path.endswith(".model"):
            return path

        return path + ".model"

    def _train_bpe(self, corpus: NestedText) -> None:
        """
        Обучение BPE.
        """

        texts = self._flatten_corpus(corpus)

        self.tokenizer = HFTokenizer(BPE(unk_token="[UNK]"))

        self.tokenizer.pre_tokenizer = Whitespace()

        trainer = BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=[
                "[UNK]",
                "[PAD]",
                "[CLS]",
                "[SEP]",
                "[MASK]",
            ],
        )

        self.tokenizer.train_from_iterator(texts, trainer=trainer)

    def _train_wordpiece(self, corpus: NestedText) -> None:
        """
        Обучение WordPiece.
        """

        texts = self._flatten_corpus(corpus)

        self.tokenizer = HFTokenizer(WordPiece(unk_token="[UNK]"))

        self.tokenizer.pre_tokenizer = Whitespace()

        trainer = WordPieceTrainer(
            vocab_size=self.vocab_size,
            special_tokens=[
                "[UNK]",
                "[PAD]",
                "[CLS]",
                "[SEP]",
                "[MASK]",
            ],
        )

        self.tokenizer.train_from_iterator(texts, trainer=trainer)

    def _train_unigram(self, corpus: NestedText) -> None:
        """
        Обучение Unigram LM.
        """

        texts = self._flatten_corpus(corpus)

        self.tokenizer = HFTokenizer(Unigram())

        self.tokenizer.pre_tokenizer = Whitespace()

        trainer = UnigramTrainer(
            vocab_size=self.vocab_size,
            special_tokens=[
                "[UNK]",
                "[PAD]",
                "[CLS]",
                "[SEP]",
                "[MASK]",
            ],
            unk_token="[UNK]",
        )

        self.tokenizer.train_from_iterator(texts, trainer=trainer)

    def _train_sentencepiece(self, corpus: NestedText) -> None:
        """
        Обучение SentencePiece.
        """

        texts = self._flatten_corpus(corpus)

        temp_dir = tempfile.mkdtemp()
        corpus_path = os.path.join(temp_dir, "corpus.txt")
        model_prefix = os.path.join(temp_dir, "sentencepiece_model")

        with open(corpus_path, "w", encoding="utf-8") as file:
            for text in texts:
                file.write(text.replace("\n", " ") + "\n")

        spm.SentencePieceTrainer.train(
            input=corpus_path,
            model_prefix=model_prefix,
            vocab_size=self.vocab_size,
            model_type="bpe",
            character_coverage=1.0,
            normalization_rule_name="identity",
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            pad_piece="[PAD]",
            unk_piece="[UNK]",
            bos_piece="[BOS]",
            eos_piece="[EOS]",
        )

        model_path = model_prefix + ".model"

        self.sp_model = spm.SentencePieceProcessor()
        self.sp_model.load(model_path)

        self.sp_model_file = model_path

    def _train_morphological(self, corpus: NestedText) -> None:
        """
        Обучение морфологического токенизатора.
        """

        texts = self._flatten_corpus(corpus)

        self.token_to_id = {
            "[PAD]": 0,
            "[UNK]": 1,
        }

        self.id_to_token = {
            0: "[PAD]",
            1: "[UNK]",
        }

        for text in texts:
            tokens = self._morphological_tokens(text)

            for token in tokens:
                if token not in self.token_to_id:
                    token_id = len(self.token_to_id)
                    self.token_to_id[token] = token_id
                    self.id_to_token[token_id] = token

    def _morphological_tokens(self, text: str) -> List[str]:
        """
        Разбивает текст на токены и приводит русские слова к начальной форме.
        """

        morph = pymorphy3.MorphAnalyzer()

        raw_tokens = re.findall(
            r"[А-Яа-яЁёA-Za-z]+|\d+(?:[.,]\d+)?|[^\w\s]",
            text,
            flags=re.UNICODE,
        )

        result = []

        for token in raw_tokens:
            if re.fullmatch(r"[А-Яа-яЁё]+", token):
                normal_form = morph.parse(token)[0].normal_form
                result.append(normal_form)
            else:
                result.append(token)

        return result

    def _encode_morphological(self, text: str) -> List[int]:
        """
        Кодирование текста морфологическим токенизатором.
        """

        tokens = self._morphological_tokens(text)

        ids = []

        for token in tokens:
            token_id = self.token_to_id.get(token, self.token_to_id["[UNK]"])
            ids.append(token_id)

        return ids

    def _decode_morphological(self, ids: List[int]) -> str:
        """
        Декодирование ID морфологического токенизатора.
        """

        tokens = []

        for token_id in ids:
            token = self.id_to_token.get(token_id, "[UNK]")

            if token != "[PAD]":
                tokens.append(token)

        text = " ".join(tokens)

        text = re.sub(r"\s+([.,!?;:%)])", r"\1", text)
        text = re.sub(r"([(])\s+", r"\1", text)

        return text