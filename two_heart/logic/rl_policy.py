from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path
from typing import Sequence

from .candidates import CARD_TO_TYPE, play_candidates
from .features import encode_action_features, encode_pass_obs, encode_play_obs
from .game import CLUB_TWO, card_suit, trick_result

try:
    import numpy as np
except ImportError:
    np = None  # Pure-Python fallback when NumPy is not installed.


WEIGHTS_MAGIC = b'THW2'
DEFAULT_WEIGHTS_PATH = Path(__file__).with_name('weights.thw')


def save_weights_file(path: str | Path, tensors: dict[str, tuple[tuple[int, ...], bytes]], meta: dict) -> None:
    """Save fp16 tensor dictionary + JSON metadata in a compact zlib-compressed binary file."""
    manifest = {
        'meta': meta,
        'tensors': [
            {'name': name, 'shape': list(shape), 'nbytes': len(raw)}
            for name, (shape, raw) in tensors.items()
        ],
    }
    header_bytes = json.dumps(manifest, separators=(',', ':')).encode('utf-8')
    payload = bytearray()
    payload.extend(struct.pack('<I', len(header_bytes)))
    payload.extend(header_bytes)
    for _, (_, raw) in tensors.items():
        payload.extend(raw)
    compressed = zlib.compress(bytes(payload), level=6)
    Path(path).write_bytes(WEIGHTS_MAGIC + compressed)


def _unpack_f16_pure(raw: bytes, shape: tuple[int, ...]):
    count = len(raw) // 2
    vals = struct.unpack(f'<{count}e', raw)
    if len(shape) == 1:
        return list(vals)
    if len(shape) == 2:
        rows, cols = shape
        return [list(vals[r * cols:(r + 1) * cols]) for r in range(rows)]
    raise ValueError(f'Unsupported tensor rank: {shape}')


def load_weights_file(path: str | Path) -> tuple[dict, dict]:
    data = Path(path).read_bytes()
    if not data.startswith(WEIGHTS_MAGIC):
        raise ValueError(f'Invalid weights file magic (expected {WEIGHTS_MAGIC!r})')
    raw = zlib.decompress(data[len(WEIGHTS_MAGIC):])
    header_len = struct.unpack('<I', raw[:4])[0]
    manifest = json.loads(raw[4:4 + header_len].decode('utf-8'))
    offset = 4 + header_len
    weights = {}
    for entry in manifest['tensors']:
        name = entry['name']
        shape = tuple(entry['shape'])
        nbytes = entry['nbytes']
        chunk = raw[offset:offset + nbytes]
        offset += nbytes
        if np is not None:
            weights[name] = np.frombuffer(chunk, dtype=np.float16).astype(np.float32).reshape(shape)
        else:
            weights[name] = _unpack_f16_pure(chunk, shape)
    return weights, manifest.get('meta', {})


def _layer_norm_np(x, w, b, eps: float = 1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _layer_norm_py(x: list[float], w: list[float], b: list[float], eps: float = 1e-5) -> list[float]:
    n = len(x)
    mean = sum(x) / n
    var = sum((v - mean) ** 2 for v in x) / n
    inv = 1.0 / math.sqrt(var + eps)
    return [(v - mean) * inv * wi + bi for v, wi, bi in zip(x, w, b)]


def _linear_py(x: list[float], w: list[list[float]], b: list[float]) -> list[float]:
    return [sum(xi * wi for xi, wi in zip(x, row)) + bi for row, bi in zip(w, b)]


def _relu_py(x: list[float]) -> list[float]:
    return [v if v > 0.0 else 0.0 for v in x]


def pass_logits_np(w: dict, obs_batch):
    """Batched NumPy forward for PassActor: obs_batch (B, PASS_OBS_DIM) -> (B, 54)."""
    x = obs_batch @ w['pass.fc1.weight'].T + w['pass.fc1.bias']
    x = np.maximum(_layer_norm_np(x, w['pass.ln1.weight'], w['pass.ln1.bias']), 0.0)
    x = x @ w['pass.fc2.weight'].T + w['pass.fc2.bias']
    x = np.maximum(_layer_norm_np(x, w['pass.ln2.weight'], w['pass.ln2.bias']), 0.0)
    return x @ w['pass.head.weight'].T + w['pass.head.bias']


def play_scores_np(w: dict, obs, act_feats):
    """Single-decision NumPy forward for PlayActor: obs (D,), act_feats (K, A) -> (K,)."""
    s = obs @ w['play.s_fc1.weight'].T + w['play.s_fc1.bias']
    s = np.maximum(_layer_norm_np(s, w['play.s_ln1.weight'], w['play.s_ln1.bias']), 0.0)
    s = s @ w['play.s_fc2.weight'].T + w['play.s_fc2.bias']
    s = np.maximum(_layer_norm_np(s, w['play.s_ln2.weight'], w['play.s_ln2.bias']), 0.0)

    a = act_feats @ w['play.a_fc1.weight'].T + w['play.a_fc1.bias']
    a = np.maximum(_layer_norm_np(a, w['play.a_ln1.weight'], w['play.a_ln1.bias']), 0.0)

    s_broad = np.broadcast_to(s, (a.shape[0], s.shape[0]))
    sa = np.concatenate([s_broad, a], axis=-1)
    h = np.maximum(sa @ w['play.q_fc1.weight'].T + w['play.q_fc1.bias'], 0.0)
    return (h @ w['play.q_head.weight'].T + w['play.q_head.bias']).reshape(-1)


class LightweightRLPolicy:
    """Zero-PyTorch runtime inference policy for 3-7 player Two Heart."""

    def __init__(self, weights_path: str | Path = DEFAULT_WEIGHTS_PATH) -> None:
        self.weights_path = Path(weights_path)
        self.w, self.meta = load_weights_file(self.weights_path)
        self.use_np = np is not None

    def _pass_logits(self, obs: Sequence[float]) -> Sequence[float]:
        w = self.w
        if self.use_np:
            x = np.asarray(obs, dtype=np.float32)
            return pass_logits_np(w, x)
        x = _linear_py(list(obs), w['pass.fc1.weight'], w['pass.fc1.bias'])
        x = _relu_py(_layer_norm_py(x, w['pass.ln1.weight'], w['pass.ln1.bias']))
        x = _linear_py(x, w['pass.fc2.weight'], w['pass.fc2.bias'])
        x = _relu_py(_layer_norm_py(x, w['pass.ln2.weight'], w['pass.ln2.bias']))
        return _linear_py(x, w['pass.head.weight'], w['pass.head.bias'])

    def select_pass(self, hand: list[int], *, seat_count: int = 3, pass_offset: int = 1) -> list[int]:
        selected: list[int] = []
        remaining = list(hand)
        for _ in range(min(3, len(hand))):
            obs = encode_pass_obs(hand, selected, pass_offset, seat_count=seat_count)
            logits = self._pass_logits(obs)
            type_to_card: dict[int, int] = {}
            for c in remaining:
                t = CARD_TO_TYPE[c]
                if t not in type_to_card:
                    type_to_card[t] = c
            best_t = max(type_to_card, key=lambda t: float(logits[t]))
            chosen = type_to_card[best_t]
            selected.append(chosen)
            remaining.remove(chosen)
        return selected

    def _play_scores(self, obs: Sequence[float], act_feats: list[list[float]]) -> Sequence[float]:
        w = self.w
        if self.use_np:
            return play_scores_np(
                w,
                np.asarray(obs, dtype=np.float32),
                np.asarray(act_feats, dtype=np.float32),
            )
        s = _linear_py(list(obs), w['play.s_fc1.weight'], w['play.s_fc1.bias'])
        s = _relu_py(_layer_norm_py(s, w['play.s_ln1.weight'], w['play.s_ln1.bias']))
        s = _linear_py(s, w['play.s_fc2.weight'], w['play.s_fc2.bias'])
        s = _relu_py(_layer_norm_py(s, w['play.s_ln2.weight'], w['play.s_ln2.bias']))

        scores = []
        for af in act_feats:
            a = _linear_py(af, w['play.a_fc1.weight'], w['play.a_fc1.bias'])
            a = _relu_py(_layer_norm_py(a, w['play.a_ln1.weight'], w['play.a_ln1.bias']))
            h = _relu_py(_linear_py(s + a, w['play.q_fc1.weight'], w['play.q_fc1.bias']))
            logit = _linear_py(h, w['play.q_head.weight'], w['play.q_head.bias'])[0]
            scores.append(logit)
        return scores

    def select_play(
        self,
        *,
        hand: list[int],
        plays: list[dict],
        first: bool,
        hearts_broken: bool,
        seat: int,
        seat_count: int = 3,
        tricks: Sequence[list[dict]],
        round_scores: Sequence[int] | None = None,
        pass_offset: int = 1,
        passed_cards: Sequence[int] | None = None,
        received_cards: Sequence[int] | None = None,
    ) -> list[int]:
        if not plays and first:
            return [CLUB_TWO]

        played_by_seat: list[list[int]] = [[] for _ in range(seat_count)]
        void_by_seat: list[set[str]] = [set() for _ in range(seat_count)]
        computed_scores = [0] * seat_count

        for trick in tricks:
            if not trick:
                continue
            l_suit = card_suit(trick[0]['cards'][0])
            for play in trick:
                p_seat = play['seat']
                p_cards = play['cards']
                played_by_seat[p_seat].extend(p_cards)
                if any(card_suit(c) != l_suit for c in p_cards):
                    void_by_seat[p_seat].add(l_suit)

        if plays:
            l_suit = card_suit(plays[0]['cards'][0])
            for play in plays:
                if any(card_suit(c) != l_suit for c in play['cards']):
                    void_by_seat[play['seat']].add(l_suit)

        if round_scores is None:
            for trick in tricks:
                if len(trick) == seat_count:
                    w_seat, pts = trick_result(trick)
                    computed_scores[w_seat] += pts
            scores = computed_scores
        else:
            scores = list(round_scores)

        obs, unseen_by_suit, opp_void_count = encode_play_obs(
            seat=seat,
            hand=hand,
            plays=plays,
            played_by_seat=played_by_seat,
            void_by_seat=void_by_seat,
            round_scores=scores,
            hearts_broken=hearts_broken,
            pass_offset=pass_offset,
            passed_cards=passed_cards,
            received_cards=received_cards,
            seat_count=seat_count,
        )
        cands = play_candidates(
            hand,
            plays,
            first=first,
            hearts_broken=hearts_broken,
            unseen_by_suit=unseen_by_suit,
            void_count_by_suit=opp_void_count,
            seat_count=seat_count,
        )
        if len(cands) == 1:
            return cands[0]

        act_feats = encode_action_features(
            hand, cands, plays, unseen_by_suit, opp_void_count, seat_count=seat_count,
        )
        logits = self._play_scores(obs, act_feats)
        best_idx = max(range(len(cands)), key=lambda i: float(logits[i]))
        return cands[best_idx]


_CACHED_POLICY: LightweightRLPolicy | None = None
_CACHED_MTIME: float | None = None


def get_rl_policy(weights_path: str | Path = DEFAULT_WEIGHTS_PATH) -> LightweightRLPolicy | None:
    """Lazy-load (and hot-reload if updated) the unified 3-7 player RL weights if present."""
    global _CACHED_POLICY, _CACHED_MTIME
    path = Path(weights_path)
    if not path.is_file():
        return None
    mtime = path.stat().st_mtime
    if _CACHED_POLICY is None or _CACHED_MTIME != mtime or _CACHED_POLICY.weights_path != path:
        _CACHED_POLICY = LightweightRLPolicy(path)
        _CACHED_MTIME = mtime
    return _CACHED_POLICY
