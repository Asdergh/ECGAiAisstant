from tokenizer import Tokenizer


tokenizer = Tokenizer(method="bpe")
tokenizer.load("saved_bpe")

text = "Уровень глюкозы выше 7.0 ммоль/л."

ids = tokenizer(text)
decoded_text = tokenizer.decode(ids)

print("ID токенов:")
print(ids)

print()

print("Декодированный текст:")
print(decoded_text)