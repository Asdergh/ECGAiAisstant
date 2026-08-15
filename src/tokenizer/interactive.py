from tokenizer import Tokenizer


corpus = [
    [
        [
            "Уровень глюкозы в плазме натощак выше 7.0 ммоль/л.",
            "Это может указывать на сахарный диабет.",
            "Пациенту рекомендуется повторная диагностика.",
            "Большие языковые модели используют токенизацию текста.",
            "Токенизатор переводит текст в числовые идентификаторы.",
            "Алгоритмы BPE и WordPiece разбивают слова на субслова.",
            "SentencePiece может работать без предварительного разделения текста.",
            "Морфологическая токенизация приводит слова к начальной форме."
        ]
    ]
]


print("Выберите метод токенизации:")
print("1 - bpe")
print("2 - wordpiece")
print("3 - unigram")
print("4 - sentencepiece")
print("5 - morphological")

choice = input("Введите номер метода: ")

methods = {
    "1": "bpe",
    "2": "wordpiece",
    "3": "unigram",
    "4": "sentencepiece",
    "5": "morphological",
}

method = methods.get(choice)

if method is None:
    print("Ошибка: неизвестный метод")
    exit()


if method == "sentencepiece":
    vocab_size = 80
elif method == "morphological":
    vocab_size = 100
else:
    vocab_size = 100


tokenizer = Tokenizer(method=method, vocab_size=vocab_size)

print()
print(f"Обучаем токенизатор методом: {method}")

tokenizer.train(corpus)

print("Токенизатор обучен.")
print()

text = input("Введите текст для токенизации: ")

ids = tokenizer(text)
decoded_text = tokenizer.decode(ids)

print()
print("ID токенов:")
print(ids)

print()
print("Декодированный текст:")
print(decoded_text)

save_answer = input("\nСохранить токенизатор? да/нет: ")

if save_answer.lower() == "да":
    save_name = f"saved_{method}"
    tokenizer.save(save_name)
    print(f"Токенизатор сохранён как: {save_name}")