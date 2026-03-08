import torch
import torch.nn as nn
import os
from omegaconf import (OmegaConf, DictConfig)
from collections import namedtuple
from itertools import product
from ..types import *




_ACTIVATIONS = {
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "softmax": nn.Softmax,
    "relu": nn.ReLU,
    "gelu": nn.GELU,
}
get_activation = lambda activation: (
    nn.Identity() if activation not in _ACTIVATIONS
    else _ACTIVATIONS[activation](dim=-1) if activation == "softmax"
    else _ACTIVATIONS[activation]()
)


_CONFIGS_REGISTRY: Dict[str, Dict[str, Any]] = {}
def register_config(name: str) -> Any:
    def decorator(cls: Any) -> Any:
        if not is_dataclass(cls):
            raise TypeError(f"instance cls is not a dataclass: {type(cls)}, {cls.__mro__}")
        if name in _CONFIGS_REGISTRY:
            raise KeyError("{name} already in configs registry")
        if cls.name is None:
            cls.name = name
        _CONFIGS_REGISTRY[name] = cls
        return cls
    return decorator

_ENCODERS_REGISTRY = {}
def register_encoder(name: str):
    def decorator(cls: Any) -> Any:
        if not (nn.Module in cls.__mro__):
            raise TypeError(f"unknow model type: {type(cls)}")
        if name in _ENCODERS_REGISTRY:
            raise KeyError(f"encoder: {name} if already registerd")
        _ENCODERS_REGISTRY[name] = cls
        return cls
    return decorator

def load_model(config: Union[str, Any]) -> nn.Module:
    if isinstance(config, str):
        config = OmegaConf.load(config)
    return _ENCODERS_REGISTRY[config.name](config)



@dataclass
class ECGEncoderConfig:
    num_heads: Optional[int]=4
    encoder2include: Optional[List[str]]=field(default_factory=lambda: ["lstm", "vit"])
    checkpoints: Dict[str, str]=field(default_factory=lambda: {})
    apply_last_normalization: Optional[bool]=True
    randomize_normaliation: Optional[bool]=True
    activation_fn: Optional[str]="tanh"
    fusion_features_size: Optional[int]=312
    dropout_rate: Optional[float]=0.45

class FusionManager():

    def __init__(self):
        # print(type(checkpoints))
        self._base: ECGEncoderConfig = ECGEncoderConfig()
        self._encoders_cfg: Dict[str, Any] = {}
        
    def _back2structured(self, dict_cfg) -> Any:
        return _CONFIGS_REGISTRY[dict_cfg.name](**dict_cfg)
    
    def build_config(self) -> None:
        # Создаём новые экземпляры конфигураций из всех зарегистрированных config-классов
        self._base = ECGEncoderConfig()
        self._encoders_cfg = {
            name: cfg_cls() for name, cfg_cls in _CONFIGS_REGISTRY.items()
        }

    def save_config(self, path: str, split_mode: Optional[bool]=False) -> None:
        base_cfg = OmegaConf.structured(self._base)
        if (not split_mode) and \
            (os.path.isfile(path)):
            config = OmegaConf.merge({
                "base": base_cfg,
                "encoders": {
                    k: OmegaConf.structured(c) 
                    for (k, c) in self._encoders_cfg.items()
                }
            })
            OmegaConf.save(config, path)
        else:
            if not os.path.exists(path):
                os.mkdir(path)
            cfgs = [
                (os.path.join(path, f"{k}.yaml"), OmegaConf.structured(c)) 
                for (k, c) in self._encoders_cfg.items()
            ]
            OmegaConf.save(base_cfg, os.path.join(path, f"base.yaml"))
            for (fname, cfg) in cfgs:
                OmegaConf.save(cfg, fname) 
                
            
    def load_config(self, source: Union[str, List[str]]) -> None:
        if isinstance(source, str) \
            and os.path.isfile(source):
            cfg = OmegaConf.load(source)
            self._base = cfg.base
            self._encoders_cfg = {
                k: self._back2structured(c)
                for (k, c) in cfg.encoders.items()
            }
        else:
            base_source = os.path.join(source, "base.yaml")
            if isinstance(source, str):
                source = [os.path.join(source, f) for f in os.listdir(source)]
            self._encoders_cfg = {
                os.path.basename(f).split(".")[0]: \
                    self._back2structured(OmegaConf.load(f)) 
                for f in source 
                if "base" not in f
            }
            if os.path.exists(base_source):
                self._base = OmegaConf.load(base_source)
            else:
                self._base = ECGEncoderConfig()
            
                
                
                
    
            
            


   











