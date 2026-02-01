import torch 
import math
import os
import torch.nn as nn
import torch.nn.functional as F
from itertools import permutations

from omegaconf import OmegaConf
from .recurent import (RecurrentEncoderConfig, AdaptiveLayerNormalization)
from .visual import (VITTransformerConfig, VITSelfAttention)
from .registry import (FusionManager, load_model, get_activation, _ENCODERS_REGISTRY)
from ..types import *



class FCBlock(nn.Module):

    def __init__(
        self,
        in_features_size: Optional[int]=None,
        out_features_size: Optional[int]=None,
        dropout_rate: Optional[float]=0.45,
        activation_fn: Optional[str]="relu"
    ) -> None:
        super(FCBlock, self).__init__()
        self.fc1 = nn.Linear(in_features_size, out_features_size)
        self.act_fn = get_activation(activation_fn)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(out_features_size, out_features_size)
    
    def forward(self, input: SequenceTensor) -> SequenceTensor:
        x = self.fc1(input)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x
    
class FusionEncoder(nn.Module):
    def __init__(self, source_cfg: Optional[str]=None) -> None:
        super(FusionEncoder, self).__init__()

        self.manager = FusionManager()
        if (source_cfg is not None) \
            and (os.path.exists(source_cfg)):
            self.manager.load_config(source_cfg)
        else:
            self.manager.build_config()
        
        self.cfg = self.manager._base
        self.encoders = nn.ModuleDict({
            k: load_model(c) 
            for (k, c) in self.manager._encoders_cfg.items()
        })
        encodersN = len(self.encoders)
        self.projections = nn.ModuleDict({
            k: nn.Sequential(
                nn.Linear((
                    c.out_features_size 
                    if c.out_features_size is not None
                    else c.hiden_features_size
                ), self.cfg.fusion_features_size),
                get_activation(self.cfg.activation_fn)
            ) for (k, c) in self.manager._encoders_cfg.items()
        })
        self.dropout = nn.Dropout(self.cfg.dropout_rate)
        self.attention_vs = VITSelfAttention(hiden_features_size=encodersN * self.cfg.fusion_features_size)
        self.attention_sv = VITSelfAttention(hiden_features_size=encodersN * self.cfg.fusion_features_size)
        if self.cfg.apply_last_normalization:
            self.ada_norm = AdaptiveLayerNormalization(self.cfg.fusion_features_size,
                                                       self.cfg.randomize_normaliation)
    

    def forward(self, seq_input: SequenceTensor, freq_input: ImageTensor) -> Dict[str, Any]:
        
        freq_tokens = self.encoders["vit"](freq_input)
        freq_tokens = self.projections["vit"](freq_tokens)
        seq_tokens = self.encoders["lstm"](seq_input)
        seq_tokens = self.projections["lstm"](seq_tokens)
        
        tokens_vs = torch.cat([freq_tokens, seq_tokens], dim=-1)
        vs_attention_weights = self.attention_vs(tokens_vs)      
        
        tokens_sv = torch.cat([seq_tokens, freq_tokens], dim=-1)
        sv_attention_weights = self.attention_sv(tokens_sv)

        h = self.cfg.fusion_features_size
        features = F.softmax(sv_attention_weights[..., :h] \
                            + sv_attention_weights[..., h:] \
                            + vs_attention_weights[..., :h]  \
                            + vs_attention_weights[..., h:], dim=-1)
        
        features = self.ada_norm(features)
        features = self.dropout(features)
        return features
        
        
        
        

        




if __name__ == "__main__":
    model = FusionEncoder()
    print(model)
    print(sum([p.numel() for p in model.parameters()]))
    test1 = torch.normal(0, 1, (10, 1000, 128))
    test2 = torch.normal(0, 1, (10, 1, 224, 448))
    output = model(test1, test2)
    print(output.size())
    # model.build_fusion_encoder()
    # test_sq = torch.normal(0, 1, (10, 1000, 128))
    # test_specs = torch.normal(0, 1, (10, 1, 224, 448))
    # output = model(test_sq, test_specs)
    # print(output.size())












