import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .encoders.hf_encoder import HFEncoderConfig, HFEncoder
from .heads import SemanticHead, SemanticHeadConfig


def example_dataset(num_samples=100, image_size=(224, 224), num_classes=5):
    # заглушка: возвращаем случайные "изображения" (например спектрограммы)
    # формат (B,1,H,W); модели HF будут автоматически дублировать канал и
    # ресайзить.
    h, w = image_size
    x_img = torch.randn(num_samples, 1, h, w)
    y = torch.randint(0, num_classes, (num_samples,))
    ds = TensorDataset(x_img, y)
    return ds


if __name__ == "__main__":
    # создаём энкодер с CLS токеном
    enc_cfg = HFEncoderConfig(
        hf_model_name="google/vit-base-patch16-224-in21k",
        pretrained=True,
        data_domain="visual",
        use_cls=True,
    )
    encoder = HFEncoder(enc_cfg)

    # размер выходного пространства (после проекции, если есть)
    cls_dim = enc_cfg.hiden_features_size
    head_cfg = SemanticHeadConfig(input_dim=cls_dim, num_classes=10, hidden_dim=cls_dim)
    head = SemanticHead(head_cfg)

    # простой тренинг на случайных данных
    ds = example_dataset(num_samples=200, image_size=(224,224), num_classes=10)
    loader = DataLoader(ds, batch_size=8, shuffle=True)

    model = nn.Sequential(encoder, head)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(2):
        for x, label in loader:
            optimizer.zero_grad()
            # энкодер возвращает (B, L, C) with CLS at pos0
            out_seq = encoder(x)
            # извлекаем первый токен из последовательности
            cls = out_seq[:, 0, :]
            logits = head(cls)
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()
        print(f"epoch {epoch} loss {loss.item():.4f}")

    # сохраняем веса
    torch.save(model.state_dict(), "semantic_weights.pt")
