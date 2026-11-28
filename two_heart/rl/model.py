from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..logic.candidates import CARD_TYPE_COUNT
from ..logic.features import (
    PASS_CRITIC_DIM, PASS_OBS_DIM, PLAY_ACT_DIM, PLAY_CRITIC_DIM, PLAY_OBS_DIM,
)
from ..logic.rl_policy import save_weights_file


def _ortho_init(module: nn.Module, gain: float = math.sqrt(2.0)) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        nn.init.zeros_(module.bias)


class PassActor(nn.Module):
    def __init__(self, obs_dim: int = PASS_OBS_DIM, hidden: int = 256) -> None:
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, CARD_TYPE_COUNT)

        _ortho_init(self.fc1)
        _ortho_init(self.fc2)
        _ortho_init(self.head, gain=0.01)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.ln1(self.fc1(obs)))
        x = F.relu(self.ln2(self.fc2(x)))
        return self.head(x)


class PassCritic(nn.Module):
    def __init__(self, critic_dim: int = PASS_CRITIC_DIM, hidden: int = 384) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(critic_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
        for m in self.net[:-1]:
            _ortho_init(m)
        _ortho_init(self.net[-1], gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class PlayActor(nn.Module):
    def __init__(
        self,
        obs_dim: int = PLAY_OBS_DIM,
        act_dim: int = PLAY_ACT_DIM,
        state_hidden1: int = 320,
        state_hidden2: int = 256,
        act_hidden: int = 128,
        scorer_hidden1: int = 192,
        scorer_hidden2: int = 128,
    ) -> None:
        super().__init__()
        self.s_fc1 = nn.Linear(obs_dim, state_hidden1)
        self.s_ln1 = nn.LayerNorm(state_hidden1)
        self.s_fc2 = nn.Linear(state_hidden1, state_hidden2)
        self.s_ln2 = nn.LayerNorm(state_hidden2)

        self.a_fc1 = nn.Linear(act_dim, act_hidden)
        self.a_ln1 = nn.LayerNorm(act_hidden)

        self.q_fc1 = nn.Linear(state_hidden2 + act_hidden, scorer_hidden1)
        self.q_ln1 = nn.LayerNorm(scorer_hidden1)
        self.q_fc2 = nn.Linear(scorer_hidden1, scorer_hidden2)
        self.q_head = nn.Linear(scorer_hidden2, 1)

        # Tiny partial-observation value head (trained on detached state embedding) for 1-trick PIMC search.
        self.v_fc1 = nn.Linear(state_hidden2, 128)
        self.v_head = nn.Linear(128, 1)

        _ortho_init(self.s_fc1)
        _ortho_init(self.s_fc2)
        _ortho_init(self.a_fc1)
        _ortho_init(self.q_fc1)
        _ortho_init(self.q_fc2)
        _ortho_init(self.q_head, gain=0.01)
        _ortho_init(self.v_fc1)
        _ortho_init(self.v_head, gain=1.0)

    def encode_state(self, obs: torch.Tensor) -> torch.Tensor:
        s = F.relu(self.s_ln1(self.s_fc1(obs)))
        return F.relu(self.s_ln2(self.s_fc2(s)))

    def obs_value(self, obs: torch.Tensor, *, detach_state: bool = True) -> torch.Tensor:
        s = self.encode_state(obs)
        if detach_state:
            s = s.detach()
        return self.v_head(F.relu(self.v_fc1(s))).squeeze(-1)

    def forward(self, obs: torch.Tensor, act_feats: torch.Tensor) -> torch.Tensor:
        s = self.encode_state(obs)
        a = F.relu(self.a_ln1(self.a_fc1(act_feats)))
        s_exp = s.unsqueeze(1).expand(-1, a.size(1), -1)
        h = F.relu(self.q_ln1(self.q_fc1(torch.cat([s_exp, a], dim=-1))))
        h = F.relu(self.q_fc2(h))
        return self.q_head(h).squeeze(-1)


class PlayCritic(nn.Module):
    def __init__(self, critic_dim: int = PLAY_CRITIC_DIM, hidden1: int = 512, hidden2: int = 384) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(critic_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.LayerNorm(hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, 1),
        )
        for m in self.net[:-1]:
            _ortho_init(m)
        _ortho_init(self.net[-1], gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TwoHeartAgent(nn.Module):
    """Unified 3-7 player Pass + Play Actor-Critic with full-information CTDE critics."""

    def __init__(self) -> None:
        super().__init__()
        self.pass_actor = PassActor()
        self.pass_critic = PassCritic()
        self.play_actor = PlayActor()
        self.play_critic = PlayCritic()

    def actor_numpy_weights(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for prefix, mod in (('pass', self.pass_actor), ('play', self.play_actor)):
            for name, param in mod.state_dict().items():
                out[f'{prefix}.{name}'] = param.detach().cpu().numpy().astype(np.float32, copy=True)
        return out

    def export_lightweight(self, path: str | Path, meta: dict | None = None) -> None:
        tensors: dict[str, tuple[tuple[int, ...], bytes]] = {}
        for prefix, mod in (('pass', self.pass_actor), ('play', self.play_actor)):
            for name, param in mod.state_dict().items():
                arr = param.detach().cpu().numpy().astype(np.float16)
                tensors[f'{prefix}.{name}'] = (tuple(arr.shape), arr.tobytes())
        save_weights_file(path, tensors, meta or {})
