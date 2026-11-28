from __future__ import annotations

import random as py_random
from dataclasses import dataclass, field

from ..logic.candidates import CARD_TO_TYPE, CARD_TYPE_COUNT, play_candidates
from ..logic.features import (
    DECK_BY_SEATS, encode_action_features, encode_pass_critic, encode_pass_obs,
    encode_play_critic, encode_play_obs,
)
from ..logic.game import (
    CLUB_TWO, DECK, card_rank, card_suit, components, smaller_component, sorted_hand, trick_result,
)


def round_target_reward(added: list[int], seat: int) -> float:
    """Zero-sum + absolute terminal score objective generalized for 3-7 players."""
    n = len(added)
    me = added[seat]
    mean_others = (sum(added) - me) / float(n - 1)
    return (-me + 0.5 * (mean_others - me)) / 52.0


@dataclass
class TwoHeartEnv:
    """Fast, exact 3-7 player Two Heart environment supporting Pass and Play phases."""

    seat_count: int = 3
    rng: py_random.Random = field(default_factory=py_random.Random)
    hands: list[list[int]] = field(default_factory=list)
    pass_offset: int = 1
    pass_selected: list[list[int]] = field(default_factory=list)
    received: list[list[int]] = field(default_factory=list)
    phase: str = 'pass'  # 'pass' | 'play' | 'done'
    turn: int = 0
    trick_number: int = 1
    hearts_broken: bool = False
    plays: list[dict] = field(default_factory=list)
    tricks: list[list[dict]] = field(default_factory=list)
    played_by_seat: list[list[int]] = field(default_factory=list)
    void_by_seat: list[set[str]] = field(default_factory=list)
    scores: list[int] = field(default_factory=list)
    added: list[int] = field(default_factory=list)
    shooter: int | None = None
    cum_trick_reward: list[float] = field(default_factory=list)
    throws_attempted: list[int] = field(default_factory=list)
    throws_succeeded: list[int] = field(default_factory=list)

    def reset(
        self,
        *,
        seat_count: int | None = None,
        hands: list[list[int]] | None = None,
        pass_offset: int | None = None,
    ) -> None:
        if seat_count is not None:
            self.seat_count = seat_count
        elif hands is not None:
            self.seat_count = len(hands)
        n = self.seat_count

        if hands is None:
            cards = list(DECK_BY_SEATS[n])
            self.rng.shuffle(cards)
            self.hands = [sorted_hand(cards[seat::n]) for seat in range(n)]
        else:
            self.hands = [sorted_hand(list(h)) for h in hands]

        self.pass_offset = pass_offset if pass_offset is not None else self.rng.randint(1, n - 1)
        self.pass_selected = [[] for _ in range(n)]
        self.received = [[] for _ in range(n)]
        self.phase = 'pass'
        self.turn = 0
        self.trick_number = 1
        self.hearts_broken = False
        self.plays = []
        self.tricks = []
        self.played_by_seat = [[] for _ in range(n)]
        self.void_by_seat = [set() for _ in range(n)]
        self.scores = [0] * n
        self.added = [0] * n
        self.shooter = None
        self.cum_trick_reward = [0.0] * n
        self.throws_attempted = [0] * n
        self.throws_succeeded = [0] * n

    # ---- Pass Phase ----

    def pass_mask_and_map(self, seat: int) -> tuple[list[bool], dict[int, int]]:
        selected_set = set(self.pass_selected[seat])
        mask = [False] * CARD_TYPE_COUNT
        type_to_card: dict[int, int] = {}
        for c in self.hands[seat]:
            if c in selected_set:
                continue
            t = CARD_TO_TYPE[c]
            if not mask[t]:
                mask[t] = True
                type_to_card[t] = c
        return mask, type_to_card

    def get_pass_state(self, seat: int) -> tuple[list[float], list[float], list[bool], dict[int, int]]:
        obs = encode_pass_obs(
            self.hands[seat], self.pass_selected[seat], self.pass_offset, seat_count=self.seat_count,
        )
        critic = encode_pass_critic(obs, seat, self.hands, self.pass_offset, self.seat_count)
        mask, type_to_card = self.pass_mask_and_map(seat)
        return obs, critic, mask, type_to_card

    def step_pass_card(self, seat: int, card_id: int) -> None:
        self.pass_selected[seat].append(card_id)

    def finish_pass_phase(self) -> None:
        n = self.seat_count
        assert all(len(p) == 3 for p in self.pass_selected)
        new_hands = []
        for seat in range(n):
            src = (seat - self.pass_offset) % n
            recv = list(self.pass_selected[src])
            self.received[seat] = recv
            out_set = set(self.pass_selected[seat])
            new_hands.append(sorted_hand([c for c in self.hands[seat] if c not in out_set] + recv))
        self.hands = new_hands
        self.phase = 'play'
        opener = next(s for s in range(n) if CLUB_TWO in self.hands[s])
        self.turn = opener
        self.step_play([CLUB_TWO])

    # ---- Play Phase ----

    def get_play_state(self) -> tuple[int, list[float], list[float], list[list[int]], list[list[float]]]:
        seat = self.turn
        obs, unseen_by_suit, opp_void_count = encode_play_obs(
            seat=seat,
            hand=self.hands[seat],
            plays=self.plays,
            played_by_seat=self.played_by_seat,
            void_by_seat=self.void_by_seat,
            round_scores=self.scores,
            hearts_broken=self.hearts_broken,
            pass_offset=self.pass_offset,
            passed_cards=self.pass_selected[seat],
            received_cards=self.received[seat],
            seat_count=self.seat_count,
        )
        critic = encode_play_critic(obs, seat, self.hands, self.seat_count)
        cands = play_candidates(
            self.hands[seat],
            self.plays,
            first=(self.trick_number == 1 and not self.plays),
            hearts_broken=self.hearts_broken,
            unseen_by_suit=unseen_by_suit,
            void_count_by_suit=opp_void_count,
            seat_count=self.seat_count,
        )
        act_feats = encode_action_features(
            self.hands[seat], cands, self.plays, unseen_by_suit, opp_void_count,
            seat_count=self.seat_count,
        )
        return seat, obs, critic, cands, act_feats

    def _try_throw(self, seat: int, cards: list[int]) -> list[int]:
        parts = components(cards)
        if len(parts) <= 1:
            return cards
        self.throws_attempted[seat] += 1
        suit = card_suit(cards[0])
        n = self.seat_count
        for offset in range(1, n):
            other_seat = (seat + offset) % n
            for part in parts:
                smaller = smaller_component(self.hands[other_seat], suit, part)
                if smaller:
                    forced = max(cards, key=card_rank)
                    return [forced]
        self.throws_succeeded[seat] += 1
        return cards

    def step_play(self, cards: list[int]) -> list[float]:
        """Apply play for current turn seat. Returns incremental rewards [r0..r_{N-1}]."""
        n = self.seat_count
        seat = self.turn
        if not self.plays:
            cards = self._try_throw(seat, cards)
        cards = sorted_hand(cards)
        card_set = set(cards)
        self.hands[seat] = [c for c in self.hands[seat] if c not in card_set]

        if self.plays:
            l_suit = card_suit(self.plays[0]['cards'][0])
            if any(card_suit(c) != l_suit for c in cards):
                self.void_by_seat[seat].add(l_suit)

        self.plays.append({'seat': seat, 'cards': cards})
        if not self.hearts_broken:
            if any(DECK[c].suit == 'h' and not DECK[c].is_joker for c in cards):
                self.hearts_broken = True

        rewards = [0.0] * n
        if len(self.plays) == n:
            winner, pts = trick_result(self.plays)
            self.scores[winner] += pts
            for play in self.plays:
                self.played_by_seat[play['seat']].extend(play['cards'])
            self.tricks.append(self.plays)
            self.plays = []
            self.trick_number += 1
            self.turn = winner

            if pts > 0:
                other_coef = 0.5 / float(n - 1)
                for s in range(n):
                    r = (-1.5 * pts if s == winner else other_coef * pts) / 52.0
                    rewards[s] += r
                    self.cum_trick_reward[s] += r

            if not self.hands[seat] or sum(self.scores) >= 52:
                self.phase = 'done'
                for s in range(n):
                    self.hands[s] = []
                self.shooter = next((s for s in range(n) if self.scores[s] >= 50), None)
                for s in range(n):
                    if self.shooter is None:
                        self.added[s] = self.scores[s]
                    else:
                        self.added[s] = 0 if s == self.shooter else 52
                for s in range(n):
                    target = round_target_reward(self.added, s)
                    rewards[s] += target - self.cum_trick_reward[s]
        else:
            self.turn = (seat + 1) % n

        return rewards
