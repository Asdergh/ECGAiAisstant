from tokenizer import Tokenizer


corpus = [
    [
        [
            "Уровень глюкозы в плазме натощак выше 7.0 ммоль/л.",
            "Это может указывать на сахарный диабет.",
            "Пациенту рекомендуется повторная диагностика."
        ]
    ]
]


tokenizer = Tokenizer(method="bpe", vocab_size=100)

tokenizer.train(corpus)

text = "Уровень глюкозы выше 7.0 ммоль/л."

ids = tokenizer(text)
decoded_text = tokenizer.decode(ids)

print("Исходный текст:")
print(text)

print()

print("ID токенов:")
print(ids)

print()

print("Декодированный текст:")
print(decoded_text)

tokenizer.save("saved_bpe")