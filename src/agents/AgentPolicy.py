import os
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import numpy as np

from typing import Any, Dict, Optional

from ..models.encoders.hf_encoder import HFEncoderConfig, HFEncoder
from ..models.heads import SemanticHead, SemanticHeadConfig, PolicyHead, ValueHead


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


class PPOAgent:
    """Агент PPO, использующий энкодер в качестве извлекателя признаков 
    для сетей политики и ценности."""

    def __init__(self, cfg_path: str):
        with open(cfg_path) as f:
            self.cfg: Dict[str, Any] = yaml.safe_load(f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_actions = self.cfg["model"]["num_actions"]
        self._prepare_data()
        self._build_model()

        # Гипперпараметры PPO
        ppo_cfg = self.cfg.get("ppo", {})
        self.clip_epsilon = ppo_cfg.get("clip_epsilon", 0.2)
        self.gamma = ppo_cfg.get("gamma", 0.99)
        self.gae_lambda = ppo_cfg.get("gae_lambda", 0.95)
        self.ppo_epochs = ppo_cfg.get("ppo_epochs", 4)
        self.lr = float(ppo_cfg.get("lr", 3e-4))

        self.optimizer = torch.optim.Adam([
            {'params': self.policy.parameters()},
            {'params': self.value.parameters()}
        ], lr=self.lr)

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
        self.encoder = HFEncoder(enc_cfg).to(self.device)
        cls_dim = enc_cfg.hiden_features_size
        self.policy = PolicyHead(cls_dim, self.num_actions).to(self.device)
        self.value = ValueHead(cls_dim).to(self.device)

    def get_action(self, state):
        """Получение action, log_prob, value для батча состояний."""
        with torch.no_grad():
            features = self.encoder(state.to(self.device))
            if features.ndim == 3:
                features = features[:, 0, :]
            logits = self.policy(features)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            value = self.value(features)
        return action.cpu(), log_prob.cpu(), value.cpu()

    def compute_advantages(self, rewards, values, next_values, dones):
        """Рассчет GAE преимущества и возвращений."""
        advantages = []
        gae = 0
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_val = next_values[t]
            else:
                next_val = values[t + 1]
            delta = rewards[t] + self.gamma * next_val * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        advantages = torch.stack(advantages).to(self.device)
        returns = advantages + values
        return advantages, returns

    def update(self, states, actions, old_log_probs, advantages, returns):
        """Обновление PPO с обрезанной потерей."""
        for _ in range(self.ppo_epochs):
            features = self.encoder(states.to(self.device))
            if features.ndim == 3:
                features = features[:, 0, :]
            new_logits = self.policy(features)
            new_dist = torch.distributions.Categorical(logits=new_logits)
            new_log_probs = new_dist.log_prob(actions.to(self.device))

            ratio = torch.exp(new_log_probs - old_log_probs.to(self.device))
            clipped_ratio = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon)
            policy_loss = -torch.min(ratio * advantages.to(self.device), clipped_ratio * advantages.to(self.device)).mean()

            new_values = self.value(features)
            value_loss = nn.MSELoss()(new_values, returns.to(self.device))

            loss = policy_loss + 0.5 * value_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            print(f"PPO update loss: {loss.item():.4f}")

    def collect_rollout(self):
        """Сбор одноступенчатого rollout из батча данных для обучения."""
        states, labels = next(iter(self.train_loader))
        states = states.to(self.device)
        actions, log_probs, values = self.get_action(states)
        rewards = (actions == labels).float()
        dones = torch.ones_like(rewards)  # один шаг - всегда терминальный
        next_values = torch.zeros_like(values)  
        return states.cpu(), actions, log_probs, values, rewards, dones, next_values

    def train(self):
        epochs = self.cfg.get("training", {}).get("epochs", 10)
        for ep in range(epochs):
            # Сбор rollout
            states, actions, log_probs, values, rewards, dones, next_values = self.collect_rollout()
            advantages, returns = self.compute_advantages(rewards, values, next_values, dones)
            self.update(states, actions, log_probs, advantages, returns)
            print(f"Epoch {ep} completed")
            self.evaluate()

    def evaluate(self):
        self.policy.eval()
        self.value.eval()
        total, correct = 0, 0
        with torch.no_grad():
            for states, labels in self.val_loader:
                states = states.to(self.device)
                features = self.encoder(states)
                if features.ndim == 3:
                    features = features[:, 0, :]
                logits = self.policy(features)
                preds = logits.argmax(dim=-1).cpu()
                total += labels.size(0)
                correct += (preds == labels).sum().item()
        print(f"Val acc: {correct / total:.4f}")
        self.policy.train()
        self.value.train()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Agent trainer")
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument("--agent", choices=["semantic", "ppo"], default="semantic", help="Agent type")
    args = parser.parse_args()
    if args.agent == "semantic":
        agent = SemanticAgent(args.config)
    elif args.agent == "ppo":
        agent = PPOAgent(args.config)
    agent.train()
