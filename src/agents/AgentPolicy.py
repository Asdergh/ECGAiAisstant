import os
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from typing import Any, Dict, Optional

from models.encoders.hf_encoder import HFEncoderConfig, HFEncoder
from models.heads import SemanticHead, SemanticHeadConfig


class SimpleEEGDataset(Dataset):
    """Минимальный датасет для файлов-спектрограмм или numpy-массивов.

    Ожидает структуру каталога:
        root/
            class0/
                sample1.npy
                sample2.npy
            class1/
                ...
    или можно задать ``label_file`` с двумя столбцами: путь + метка.
    Каждый файл должен содержать тензор формы (1,H,W) или (C,H,W).
    """

    def __init__(
        self,
        root: str,
        label_file: Optional[str] = None,
        transform: Optional[Any] = None,
    ):
        self.samples = []  # list of (path, label)
        if label_file is not None:
            with open(label_file, "r") as f:
                for line in f:
                    path, lbl = line.strip().split(",")
                    self.samples.append((os.path.join(root, path), int(lbl)))
        else:
            for lbl_str in os.listdir(root):
                lbl_path = os.path.join(root, lbl_str)
                if not os.path.isdir(lbl_path):
                    continue
                lbl = int(lbl_str)
                for fname in os.listdir(lbl_path):
                    if fname.endswith(".npy"):
                        self.samples.append((os.path.join(lbl_path, fname), lbl))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, lbl = self.samples[idx]
        arr = torch.from_numpy(np.load(path))
        if self.transform is not None:
            arr = self.transform(arr)
        return arr, lbl


class SemanticAgent:
    """Базовый агент для обучения/оценки модели распознавания по EEG.

    Конфигурация YAML должна содержать:

    ```yaml
    data:
      train_root: path/to/train
      val_root: path/to/val
      batch_size: 16
      image_size: [224,224]
    model:
      hf_model_name: google/vit-base-patch16-224-in21k
      pretrained: true
      use_cls: true
      num_classes: 5
    training:
      epochs: 10
      lr: 1e-4
    ```

    Таким образом агент сможет создать датасеты, модель и запустить
    цикл обучения/валидации. Нужно будет предоставить
    реальные данные в одном из описанных форматов (папки по классам или
    CSV с путями) и указать ожидаемые размеры и набор меток.
    """

    def __init__(self, cfg_path: str):
        with open(cfg_path) as f:
            self.cfg: Dict[str, Any] = yaml.safe_load(f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._prepare_data()
        self._build_model()

    def _prepare_data(self):
        dcfg = self.cfg["data"]
        tr_trans = transforms.Compose([transforms.Resize(tuple(dcfg.get("image_size", (224, 224)))),])
        self.train_set = SimpleEEGDataset(dcfg["train_root"], transform=tr_trans)
        self.val_set = SimpleEEGDataset(dcfg["val_root"], transform=tr_trans)
        bs = dcfg.get("batch_size", 8)
        self.train_loader = DataLoader(self.train_set, batch_size=bs, shuffle=True)
        self.val_loader = DataLoader(self.val_set, batch_size=bs, shuffle=False)

    def _build_model(self):
        mcfg = self.cfg["model"]
        enc_cfg = HFEncoderConfig(
            hf_model_name=mcfg.get("hf_model_name"),
            pretrained=mcfg.get("pretrained", True),
            data_domain="visual",
            use_cls=mcfg.get("use_cls", True),
        )
        self.encoder = HFEncoder(enc_cfg)
        cls_dim = enc_cfg.hiden_features_size
        num_classes = mcfg.get("num_classes")
        head_cfg = SemanticHeadConfig(input_dim=cls_dim, num_classes=num_classes)
        self.head = SemanticHead(head_cfg)
        self.model = nn.Sequential(self.encoder, self.head).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        lr = self.cfg.get("training", {}).get("lr", 1e-4)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def train(self):
        epochs = self.cfg.get("training", {}).get("epochs", 1)
        for ep in range(epochs):
            self.model.train()
            for x, y in self.train_loader:
                x,y = x.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()
                out = self.model(x)
                # если модель возвращает (B,L,C) нужно взять CLS
                if out.ndim == 3:
                    out = out[:,0,:]
                loss = self.criterion(out, y)
                loss.backward()
                self.optimizer.step()
            print(f"epoch {ep} train loss {loss.item():.4f}")
            self.evaluate()

    def evaluate(self):
        self.model.eval()
        total, correct = 0, 0
        with torch.no_grad():
            for x, y in self.val_loader:
                x,y = x.to(self.device), y.to(self.device)
                out = self.model(x)
                if out.ndim == 3:
                    out = out[:,0,:]
                preds = out.argmax(dim=-1)
                total += y.size(0)
                correct += (preds==y).sum().item()
        print(f"val acc {correct/total:.4f}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Semantic agent trainer")
    parser.add_argument("--config", required=True, help="YAML config path")
    args = parser.parse_args()
    agent = SemanticAgent(args.config)
    agent.train()
