from __future__ import annotations

import json
import logging
import os
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from .logic.computer import (
    BOT_LEVELS, DEFAULT_BOT_LEVEL, pass_cards as computer_pass, play_cards as computer_play,
)
from .logic.game import (
    CLUB_TWO, DECK, SUITS, GameError, RuleError, card_rank, card_suit, card_view, components, deal_hands,
    follow_hint, smaller_component, sorted_hand, trick_result, validate_follow, validate_lead,
)


ROOM_ALPHABET = '23456789ABCDEFGHJKLMNPQRSTUVWXYZ'
ROOM_TTL = 30 * 60
EXPIRE_INTERVAL = 30.0
MAX_ROOMS = 256
MAX_HISTORY = 100
THROW_PENALTIES = (0, 3)
DEFAULT_THROW_PENALTY = 0
TRACKER_MODES = ('off', 'cards', 'voids')
DEFAULT_TRACKER_MODE = 'cards'
DEFAULT_LISTED = True
DEFAULT_SPECTATE_HANDS = True


class RoomError(GameError):
    def __init__(self, code: str, message: str, status: int = 400, **values: object):
        super().__init__(code, message, **values)
        self.status = status


@dataclass
class Player:
    name: str
    token: str = field(default_factory=lambda: secrets.token_urlsafe(24))
    hand: list[int] = field(default_factory=list)
    passed: list[int] | None = None
    score: int = 0
    penalty: int = 0
    total: int = 0
    added: int = 0
    computer_number: int | None = None
    bot_level: str | None = None
    autoplay: bool = False

    @property
    def computer(self) -> bool:
        return self.computer_number is not None

    @property
    def automated(self) -> bool:
        return self.computer or self.autoplay

    def to_dict(self) -> dict:
        return {
            'name': self.name,
            'token': self.token,
            'hand': list(self.hand),
            'passed': list(self.passed) if self.passed is not None else None,
            'score': self.score,
            'penalty': self.penalty,
            'total': self.total,
            'added': self.added,
            'computer_number': self.computer_number,
            'bot_level': self.bot_level,
            'autoplay': self.autoplay,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Player:
        computer_number = data.get('computer_number')
        level = data.get('bot_level')
        if computer_number is not None and level not in BOT_LEVELS:
            level = DEFAULT_BOT_LEVEL
        return cls(
            name=data['name'],
            token=data['token'],
            hand=list(data.get('hand', [])),
            passed=list(data['passed']) if data.get('passed') is not None else None,
            score=int(data.get('score', 0)),
            penalty=int(data.get('penalty', 0)),
            total=int(data.get('total', 0)),
            added=int(data.get('added', 0)),
            computer_number=computer_number,
            bot_level=level if computer_number is not None else None,
            autoplay=bool(data.get('autoplay', False)),
        )


@dataclass
class Room:
    code: str
    players: list[Player]
    limit: int
    capacity: int = 3
    throw_penalty: int = DEFAULT_THROW_PENALTY
    tracker_mode: str = DEFAULT_TRACKER_MODE
    listed: bool = DEFAULT_LISTED
    spectate_hands: bool = DEFAULT_SPECTATE_HANDS
    updated_at: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)
    revision: int = 1
    phase: str = 'lobby'
    round: int = 0
    trick_number: int = 0
    turn: int | None = None
    hearts_broken: bool = False
    plays: list[dict] = field(default_factory=list)
    last_trick: dict | None = None
    challenge: dict | None = None
    shooter: int | None = None
    early_end: bool = False
    history: deque[dict] = field(default_factory=lambda: deque(maxlen=MAX_HISTORY))
    history_version: int = 0
    turn_revision: int = field(init=False)
    cond: threading.Condition = field(default_factory=threading.Condition, init=False, repr=False, compare=False)
    closed: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.turn_revision = self.revision

    def notify(self) -> None:
        with self.cond:
            self.cond.notify_all()

    def needs_computer(self) -> bool:
        if self.phase == 'pass':
            return any(player.automated and player.passed is None for player in self.players)
        if self.phase == 'play':
            return self.turn is not None and self.players[self.turn].automated
        return False

    def touch(self, *, by_human: bool = True) -> None:
        now = time.monotonic()
        self.updated_at = now
        if by_human:
            self.last_seen = now
        self.revision += 1
        self.turn_revision = self.revision

    def mark_seen(self) -> None:
        self.last_seen = time.monotonic()

    def set_autoplay(self, seat: int, enabled: bool) -> None:
        self.mark_seen()
        player = self.players[seat]
        if player.autoplay != enabled:
            player.autoplay = enabled
            # Publish seat changes without rejecting a move on the current turn.
            self.revision += 1

    def seat_for(self, token: str) -> int:
        for seat, player in enumerate(self.players):
            if not player.computer and secrets.compare_digest(player.token, token):
                return seat
        raise RoomError('seatExpired', '当前座位会话已失效，请重新加入。', 401)

    def check_lobby_host(self, seat: int) -> None:
        if seat != 0:
            raise RoomError('hostSeats', '只有房主可以调整座位。', 403)
        if self.phase != 'lobby':
            raise RoomError('lobbySeats', '请在发牌前调整座位。', 409)

    def set_capacity(self, seat: int, capacity: int) -> None:
        self.check_lobby_host(seat)
        people = sum(not player.computer for player in self.players)
        if capacity < people:
            raise RoomError(
                'capacityTaken', f'已有 {people} 位真人入座，不能设为 {capacity} 人。', 409,
                people=people, capacity=capacity,
            )
        self.capacity = capacity
        while len(self.players) > capacity:
            self.remove_computer()
        self.touch()

    def taken_names(self) -> set[str]:
        names = {player.name.casefold() for player in self.players}
        names.update(f'bot {player.computer_number}' for player in self.players if player.computer)
        return names

    def add_computers(self, target: int, *, level: str = DEFAULT_BOT_LEVEL) -> None:
        taken = self.taken_names()
        for number in range(1, 8):
            if len(self.players) == target:
                break
            name = f'电脑 {number}'
            if name not in taken and f'bot {number}' not in taken:
                self.players.append(Player(name, computer_number=number, bot_level=level))

    def remove_computer(self) -> None:
        for seat in reversed(range(len(self.players))):
            if self.players[seat].computer:
                self.players.pop(seat)
                return
        raise RoomError('noBots', '房间里没有电脑玩家。', 409)

    def change_computers(self, seat: int, *, add: bool, level: str | None = None) -> None:
        self.check_lobby_host(seat)
        if add:
            if len(self.players) >= self.capacity:
                raise RoomError('roomFull', '房间已满。', 409)
            if level is None:
                self.add_computers(max(3, len(self.players) + 1), level=DEFAULT_BOT_LEVEL)
            else:
                self.add_computers(len(self.players) + 1, level=level)
        else:
            self.remove_computer()
        self.touch()

    def set_settings(
        self,
        seat: int,
        *,
        throw_penalty_value: int | None = None,
        tracker_mode_value: str | None = None,
        listed_value: bool | None = None,
        spectate_hands_value: bool | None = None,
    ) -> None:
        if seat != 0:
            raise RoomError('hostSettings', '只有房主可以调整规则设置。', 403)
        if self.phase not in ('lobby', 'match_end'):
            raise RoomError('lobbySettings', '请在开局前调整规则设置。', 409)
        if throw_penalty_value is not None:
            self.throw_penalty = throw_penalty_value
        if tracker_mode_value is not None:
            self.tracker_mode = tracker_mode_value
        if listed_value is not None:
            self.listed = listed_value
        if spectate_hands_value is not None:
            self.spectate_hands = spectate_hands_value
        self.touch()

    def start(
        self,
        seat: int,
        limit: int,
        *,
        fill: bool = False,
        throw_penalty_value: int | None = None,
        tracker_mode_value: str | None = None,
        listed_value: bool | None = None,
        spectate_hands_value: bool | None = None,
    ) -> None:
        if seat != 0:
            raise RoomError('hostDeal', '只有房主可以发牌。', 403)
        if self.phase not in ('lobby', 'round_end', 'match_end'):
            raise RoomError('dealRunning', '这一局正在进行。', 409)
        if len(self.players) < self.capacity:
            if not fill:
                count = self.capacity - len(self.players)
                raise RoomError('morePlayers', f'还差 {count} 位玩家。', count=count)
            fill_level = next(
                (p.bot_level for p in reversed(self.players) if p.computer and p.bot_level in BOT_LEVELS),
                DEFAULT_BOT_LEVEL,
            )
            self.add_computers(self.capacity, level=fill_level)
        if self.phase in ('lobby', 'match_end'):
            self.limit = limit
            if throw_penalty_value is not None:
                self.throw_penalty = throw_penalty_value
            if tracker_mode_value is not None:
                self.tracker_mode = tracker_mode_value
            if listed_value is not None:
                self.listed = listed_value
            if spectate_hands_value is not None:
                self.spectate_hands = spectate_hands_value
            self.round = 0
            self.history.clear()
            self.history_version = self.revision + 1
            for player in self.players:
                player.total = 0
        self.round += 1
        self.trick_number = 1
        self.hearts_broken = False
        self.plays = []
        self.last_trick = None
        self.challenge = None
        self.shooter = None
        self.early_end = False
        for player, hand in zip(self.players, deal_hands(len(self.players))):
            player.hand = hand
            player.passed = None
            player.score = 0
            player.penalty = 0
            player.added = 0
        self.phase = 'pass'
        self.turn = None
        self.touch()

    def open_trick(self, *, by_human: bool = True) -> None:
        self.phase = 'play'
        self.turn = next(seat for seat, player in enumerate(self.players) if CLUB_TWO in player.hand)
        self.play(self.turn, [CLUB_TWO], self.revision, by_human=by_human)

    @property
    def pass_offset(self) -> int:
        return (self.round - 1) % (self.capacity - 1) + 1 if self.round else 0

    def receive_from(self, seat: int) -> int:
        return (seat - self.pass_offset) % self.capacity

    def submit_pass(self, seat: int, cards: list[int], *, by_human: bool = True) -> None:
        player = self.players[seat]
        if self.phase != 'pass' or player.passed is not None:
            raise RoomError('passUnavailable', '当前不能提交换牌。', 409)
        self.check_cards(player, cards)
        if len(cards) != 3:
            raise RuleError('pickThree', '请选择 3 张手牌。')
        player.passed = cards
        if all(other.passed is not None for other in self.players):
            for other_seat, other in enumerate(self.players):
                source = self.players[self.receive_from(other_seat)]
                other.hand = sorted_hand([
                    card for card in other.hand if card not in other.passed
                ] + source.passed)
            self.open_trick(by_human=by_human)
        else:
            self.touch(by_human=by_human)

    @staticmethod
    def check_cards(player: Player, cards: list[int]) -> None:
        if not cards or len(cards) != len(set(cards)) or not set(cards).issubset(player.hand):
            raise RuleError('invalidSelection', '请从自己的手牌中选择。')

    def try_throw(self, seat: int, cards: list[int]) -> list[int]:
        parts = components(cards)
        if len(parts) == 1:
            return cards
        suit = card_suit(cards[0])
        for offset in range(1, len(self.players)):
            other_seat = (seat + offset) % len(self.players)
            for part in parts:
                smaller = smaller_component(self.players[other_seat].hand, suit, part)
                if smaller:
                    forced = max(cards, key=card_rank)
                    penalty = self.throw_penalty
                    if penalty:
                        self.players[seat].penalty += penalty
                    self.challenge = {
                        'seat': seat, 'forced': forced, 'penalty': penalty,
                    }
                    return [forced]
        return cards

    def play(self, seat: int, cards: list[int], revision: int, *, by_human: bool = True) -> None:
        if (self.phase != 'play' or self.turn != seat or type(revision) is not int
                or not self.turn_revision <= revision <= self.revision):
            raise RoomError('staleTurn', '牌桌已更新，请按当前回合出牌。', 409)
        player = self.players[seat]
        self.check_cards(player, cards)
        if self.plays:
            validate_follow(player.hand, cards, self.plays[0]['cards'], first=self.trick_number == 1)
        else:
            validate_lead(player.hand, cards, self.trick_number == 1, self.hearts_broken)
            self.challenge = None
            cards = self.try_throw(seat, cards)
        cards = sorted_hand(cards)
        player.hand = [card for card in player.hand if card not in cards]
        self.plays.append({'seat': seat, 'cards': cards})
        self.hearts_broken |= any(DECK[card].suit == 'h' and not DECK[card].is_joker for card in cards)
        if len(self.plays) == len(self.players):
            winner, points = trick_result(self.plays)
            self.players[winner].score += points
            self.last_trick = {
                'round': self.round, 'number': self.trick_number, 'plays': self.plays,
                'winner': winner, 'points': points,
            }
            self.history.append(self.last_trick)
            self.history_version = self.revision + 1
            self.plays = []
            self.trick_number += 1
            self.turn = winner
            all_scored = sum(other.score for other in self.players) >= 52
            if not player.hand or all_scored:
                self.early_end = bool(player.hand) and all_scored
                self.finish_round()
        else:
            self.turn = (seat + 1) % len(self.players)
        self.touch(by_human=by_human)

    def finish_round(self) -> None:
        self.shooter = next(
            (seat for seat, player in enumerate(self.players) if player.score >= 50), None,
        )
        for seat, player in enumerate(self.players):
            if self.shooter is None:
                player.added = player.score + player.penalty
            else:
                player.added = (0 if seat == self.shooter else 52) + player.penalty
            player.total += player.added
            player.hand = []
            player.autoplay = False
        self.turn = None
        self.phase = (
            'match_end' if any(player.total >= self.limit for player in self.players) else 'round_end'
        )

    def plan_computer_move(self) -> dict | None:
        if self.phase == 'pass':
            tasks = []
            seat_count = len(self.players)
            for seat, player in enumerate(self.players):
                if player.automated and player.passed is None:
                    level = (player.bot_level or DEFAULT_BOT_LEVEL) if player.computer else DEFAULT_BOT_LEVEL
                    tasks.append((seat, list(player.hand), seat_count, self.pass_offset, level))
            if not tasks:
                return None
            return {'kind': 'pass', 'round': self.round, 'tasks': tasks}
        if self.phase == 'play' and self.turn is not None and self.players[self.turn].automated:
            seat = self.turn
            player = self.players[seat]
            level = (player.bot_level or DEFAULT_BOT_LEVEL) if player.computer else DEFAULT_BOT_LEVEL
            seat_count = len(self.players)
            recipient = (seat + self.pass_offset) % seat_count
            source = self.players[self.receive_from(seat)] if self.round else None
            plays_copy = [{'seat': play['seat'], 'cards': list(play['cards'])} for play in self.plays]
            tricks_copy = [
                [{'seat': play['seat'], 'cards': list(play['cards'])} for play in trick['plays']]
                for trick in self.history if trick['round'] == self.round
            ]
            return {
                'kind': 'play',
                'seat': seat,
                'turn_revision': self.turn_revision,
                'kwargs': {
                    'hand': list(player.hand),
                    'plays': plays_copy,
                    'first': self.trick_number == 1,
                    'hearts_broken': self.hearts_broken,
                    'last': len(self.plays) + 1 == seat_count,
                    'seat_count': seat_count,
                    'tricks': tricks_copy,
                    'seat': seat,
                    'passed': (recipient, list(player.passed)) if player.passed else None,
                    'round_scores': [other.score for other in self.players],
                    'pass_offset': self.pass_offset,
                    'received': list(source.passed) if source and source.passed else None,
                    'level': level,
                    'throw_penalty': self.throw_penalty,
                },
            }
        return None

    def apply_computer_move(self, plan: dict, result: object) -> bool:
        before = self.revision
        if plan['kind'] == 'pass':
            if self.phase != 'pass' or self.round != plan['round']:
                return False
            for seat, cards in result:
                if seat < len(self.players):
                    player = self.players[seat]
                    if player.automated and player.passed is None:
                        self.submit_pass(seat, cards, by_human=False)
            return self.revision != before
        if plan['kind'] == 'play':
            seat = plan['seat']
            if (
                self.phase != 'play'
                or self.turn != seat
                or self.turn_revision != plan['turn_revision']
                or seat >= len(self.players)
                or not self.players[seat].automated
            ):
                return False
            self.play(seat, result, self.revision, by_human=False)
            return self.revision != before
        return False

    def advance_computer(self) -> None:
        plan = self.plan_computer_move()
        if plan is not None:
            result = compute_computer_move(plan)
            self.apply_computer_move(plan, result)

    def hint(self, seat: int) -> list[int]:
        if self.phase != 'play' or self.turn != seat:
            return []
        hand = self.players[seat].hand
        if self.plays:
            return follow_hint(hand, self.plays[0]['cards'], first=self.trick_number == 1)
        if not self.hearts_broken:
            return [next((card for card in hand if card_suit(card) != 'h'), hand[0])]
        return hand[:1]

    def remaining_cards(self) -> dict[str, list[int]]:
        remaining = {suit: [] for suit in SUITS}
        for player in self.players:
            for card in player.hand:
                remaining[card_suit(card)].append(card_rank(card))
        for ranks in remaining.values():
            ranks.sort()
        return remaining

    def void_seats(self) -> dict[str, list[int]]:
        voids = {suit: set() for suit in SUITS}
        round_tricks = [trick['plays'] for trick in self.history if trick['round'] == self.round]
        if self.plays:
            round_tricks.append(self.plays)
        for plays in round_tricks:
            if len(plays) < 2:
                continue
            lead_suit = card_suit(plays[0]['cards'][0])
            for play in plays[1:]:
                if any(card_suit(card) != lead_suit for card in play['cards']):
                    voids[lead_suit].add(play['seat'])
        return {suit: sorted(voids[suit]) for suit in SUITS}

    def summary(self) -> dict:
        return {
            'code': self.code,
            'phase': self.phase,
            'round': self.round,
            'capacity': self.capacity,
            'throwPenalty': self.throw_penalty,
            'trackerMode': self.tracker_mode,
            'listed': self.listed,
            'spectateHands': self.spectate_hands,
            'playerCount': len(self.players),
            'humanCount': sum(not player.computer for player in self.players),
            'players': [
                {
                    'name': other.name,
                    'computer': other.computer,
                    'computerNumber': other.computer_number,
                    'botLevel': other.bot_level,
                }
                for other in self.players
            ],
        }

    def view(self, seat: int | None) -> dict:
        def cards_view(cards: list[int]) -> list[dict]:
            return [card_view(card) for card in cards]

        last = self.last_trick
        challenge = self.challenge
        player = self.players[seat] if seat is not None else None
        return {
            'code': self.code, 'revision': self.revision, 'turnRevision': self.turn_revision,
            'phase': self.phase, 'you': seat, 'spectator': seat is None,
            'capacity': self.capacity, 'limit': self.limit, 'round': self.round,
            'throwPenalty': self.throw_penalty, 'trackerMode': self.tracker_mode,
            'listed': self.listed, 'spectateHands': self.spectate_hands,
            'passOffset': self.pass_offset,
            'trickNumber': self.trick_number, 'turn': self.turn,
            'historyVersion': self.history_version,
            'heartsBroken': self.hearts_broken, 'shooter': self.shooter, 'earlyEnd': self.early_end,
            'players': [
                {
                    'name': other.name, 'count': len(other.hand), 'passed': other.passed is not None,
                    'score': other.score + other.penalty,
                    'total': other.total, 'added': other.added,
                    'computer': other.computer, 'computerNumber': other.computer_number,
                    'botLevel': other.bot_level,
                    'autoplay': other.autoplay,
                }
                for other in self.players
            ],
            'hand': cards_view(player.hand) if player is not None else [],
            'spectatorHands': (
                [cards_view(other.hand) for other in self.players]
                if (seat is None and self.spectate_hands and self.phase in ('pass', 'play'))
                else None
            ),
            'hint': self.hint(seat) if seat is not None else [],
            'passed': player.passed if player is not None else None,
            'remaining': None if self.tracker_mode == 'off' else self.remaining_cards(),
            'voids': self.void_seats() if self.tracker_mode == 'voids' else None,
            'receiveFrom': self.receive_from(seat) if player is not None and player.passed is not None else None,
            'received': cards_view(self.players[self.receive_from(seat)].passed)
            if player is not None and player.passed is not None and self.phase == 'play' and self.trick_number == 1
            else [],
            'plays': plays_view(self.plays),
            'lastTrick': trick_view(last) if last else None,
            'challenge': {
                'seat': challenge['seat'],
                'forced': card_view(challenge['forced']),
                'penalty': int(challenge.get('penalty', 0)),
            } if challenge else None,
        }

    def history_view(self) -> dict:
        return {
            'version': self.history_version,
            'entries': [trick_view(trick) for trick in reversed(self.history)],
        }

    def to_dict(self, *, now_mono: float, now_wall: float) -> dict:
        age = max(0.0, now_mono - self.updated_at)
        seen_age = max(0.0, now_mono - self.last_seen)
        return {
            'code': self.code,
            'players': [player.to_dict() for player in self.players],
            'limit': self.limit,
            'capacity': self.capacity,
            'throw_penalty': self.throw_penalty,
            'tracker_mode': self.tracker_mode,
            'listed': self.listed,
            'spectate_hands': self.spectate_hands,
            'updated_at_wall': now_wall - age,
            'last_seen_wall': now_wall - seen_age,
            'revision': self.revision,
            'turn_revision': self.turn_revision,
            'phase': self.phase,
            'round': self.round,
            'trick_number': self.trick_number,
            'turn': self.turn,
            'hearts_broken': self.hearts_broken,
            'plays': self.plays,
            'last_trick': self.last_trick,
            'challenge': self.challenge,
            'shooter': self.shooter,
            'early_end': self.early_end,
            'history': list(self.history),
            'history_version': self.history_version,
        }

    @classmethod
    def from_dict(cls, data: dict, *, now_mono: float, now_wall: float) -> Room:
        updated_wall = float(data.get('updated_at_wall', now_wall))
        seen_wall = float(data.get('last_seen_wall', updated_wall))
        age = max(0.0, now_wall - updated_wall)
        seen_age = max(0.0, now_wall - seen_wall)
        raw_penalty = data.get('throw_penalty', DEFAULT_THROW_PENALTY)
        penalty = int(raw_penalty) if raw_penalty in THROW_PENALTIES else DEFAULT_THROW_PENALTY
        raw_tracker = data.get('tracker_mode', DEFAULT_TRACKER_MODE)
        tracker = raw_tracker if raw_tracker in TRACKER_MODES else DEFAULT_TRACKER_MODE
        listed_flag = bool(data.get('listed', DEFAULT_LISTED))
        spectate_hands_flag = bool(data.get('spectate_hands', DEFAULT_SPECTATE_HANDS))
        room = cls(
            code=data['code'],
            players=[Player.from_dict(p) for p in data['players']],
            limit=int(data['limit']),
            capacity=int(data.get('capacity', 3)),
            throw_penalty=penalty,
            tracker_mode=tracker,
            listed=listed_flag,
            spectate_hands=spectate_hands_flag,
            updated_at=now_mono - age,
            last_seen=now_mono - seen_age,
            revision=int(data.get('revision', 1)),
            phase=data.get('phase', 'lobby'),
            round=int(data.get('round', 0)),
            trick_number=int(data.get('trick_number', 0)),
            turn=data.get('turn'),
            hearts_broken=bool(data.get('hearts_broken', False)),
            plays=list(data.get('plays', [])),
            last_trick=data.get('last_trick'),
            challenge=data.get('challenge'),
            shooter=data.get('shooter'),
            early_end=bool(data.get('early_end', False)),
            history=deque(data.get('history', []), maxlen=MAX_HISTORY),
            history_version=int(data.get('history_version', 0)),
        )
        room.turn_revision = int(data.get('turn_revision', room.revision))
        return room


def plays_view(plays: list[dict]) -> list[dict]:
    return [{'seat': play['seat'], 'cards': [card_view(card) for card in play['cards']]} for play in plays]


def trick_view(trick: dict) -> dict:
    return {**trick, 'plays': plays_view(trick['plays'])}


def seat_capacity(value: object) -> int:
    if type(value) is not int or not 3 <= value <= 7:
        raise RoomError('invalidCapacity', '请选择 3 到 7 人。')
    return value


def bot_level(value: object) -> str:
    if not isinstance(value, str) or value not in BOT_LEVELS:
        raise RoomError('invalidBotLevel', '电脑难度无效。')
    return value


def player_name(value: object) -> str:
    if not isinstance(value, str):
        raise RoomError('enterNickname', '请输入昵称。')
    name = value.strip()
    if not 1 <= len(name) <= 16 or not all(char.isprintable() for char in name):
        raise RoomError('invalidNickname', '昵称须为 1 到 16 个可见字符。')
    return name


def score_limit(value: object) -> int:
    if type(value) is not int or not 1 <= value <= 9999:
        raise RoomError('invalidLimit', '结束分数须为 1 到 9999 的整数。')
    return value


def throw_penalty(value: object) -> int:
    if type(value) is not int or value not in THROW_PENALTIES:
        raise RoomError('invalidThrowPenalty', '甩牌惩罚设置无效。')
    return value


def tracker_mode(value: object) -> str:
    if not isinstance(value, str) or value not in TRACKER_MODES:
        raise RoomError('invalidTrackerMode', '记牌器设置无效。')
    return value


def listed_option(value: object) -> bool:
    if type(value) is not bool:
        raise RoomError('invalidListed', '大厅可见设置无效。')
    return value


def spectate_hands_option(value: object) -> bool:
    if type(value) is not bool:
        raise RoomError('invalidSpectateHands', '观战看牌设置无效。')
    return value


def compute_computer_move(plan: dict) -> object:
    """Compute a computer pass/play decision outside any room lock."""
    if plan['kind'] == 'pass':
        return [
            (
                seat,
                computer_pass(hand, seat_count=seat_count, pass_offset=pass_offset, level=level),
            )
            for seat, hand, seat_count, pass_offset, level in plan['tasks']
        ]
    return computer_play(**plan['kwargs'])


class Rooms:
    def __init__(self, *, ttl: float = ROOM_TTL) -> None:
        self.rooms: dict[str, Room] = {}
        self.ttl = ttl
        self._last_expire: float = 0.0

    @staticmethod
    def is_dir_store(path: str | Path) -> bool:
        return Path(path).suffix.lower() != '.json'

    def expire(self, *, force: bool = False) -> list[Room]:
        now = time.monotonic()
        if not force and now - self._last_expire < EXPIRE_INTERVAL:
            return []
        self._last_expire = now
        cutoff = now - self.ttl
        removed: list[Room] = []
        for code in [code for code, room in self.rooms.items() if room.last_seen < cutoff]:
            room = self.rooms.pop(code)
            with room.cond:
                room.closed = True
                room.notify()
            removed.append(room)
        return removed

    def snapshot(self) -> dict:
        self.expire(force=True)
        now_mono = time.monotonic()
        now_wall = time.time()
        return {
            'version': 1,
            'rooms': [
                room.to_dict(now_mono=now_mono, now_wall=now_wall)
                for room in self.rooms.values()
            ],
        }

    @staticmethod
    def write_snapshot(path: str | Path, payload: dict) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f'{target.name}.tmp.{os.getpid()}.{threading.get_ident()}')
        with tmp.open('w', encoding='utf-8') as handle:
            json.dump(payload, handle, ensure_ascii=False, separators=(',', ':'))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)

    @classmethod
    def write_room_file(cls, directory: str | Path, code: str, payload: dict) -> None:
        target = Path(directory) / f'{code}.json'
        cls.write_snapshot(target, payload)

    @staticmethod
    def delete_room_file(directory: str | Path, code: str) -> None:
        try:
            (Path(directory) / f'{code}.json').unlink(missing_ok=True)
        except OSError:
            logging.exception('Failed to remove expired room file %s', code)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        if not self.is_dir_store(target):
            self.write_snapshot(target, self.snapshot())
            return
        self.expire(force=True)
        target.mkdir(parents=True, exist_ok=True)
        now_mono = time.monotonic()
        now_wall = time.time()
        active_codes = set(self.rooms)
        for code, room in self.rooms.items():
            self.write_room_file(target, code, room.to_dict(now_mono=now_mono, now_wall=now_wall))
        for existing in target.glob('*.json'):
            if existing.stem not in active_codes:
                existing.unlink(missing_ok=True)

    def _load_legacy_file(self, source: Path, *, now_mono: float, now_wall: float) -> list[Room]:
        if not source.is_file():
            return []
        try:
            data = json.loads(source.read_text(encoding='utf-8'))
            loaded: list[Room] = []
            for item in data.get('rooms', []):
                room = Room.from_dict(item, now_mono=now_mono, now_wall=now_wall)
                if now_mono - room.last_seen < self.ttl:
                    loaded.append(room)
            return loaded
        except Exception:
            logging.exception('Failed to load persisted rooms from %s', source)
            return []

    def load(self, path: str | Path) -> int:
        source = Path(path)
        now_mono = time.monotonic()
        now_wall = time.time()
        if not self.is_dir_store(source):
            restored = 0
            for room in self._load_legacy_file(source, now_mono=now_mono, now_wall=now_wall):
                self.rooms[room.code] = room
                restored += 1
            return restored

        restored = 0
        if source.is_dir():
            for entry in sorted(source.glob('*.json')):
                try:
                    item = json.loads(entry.read_text(encoding='utf-8'))
                    room = Room.from_dict(item, now_mono=now_mono, now_wall=now_wall)
                except Exception:
                    logging.exception('Failed to load room file %s', entry)
                    continue
                if now_mono - room.last_seen < self.ttl:
                    self.rooms[room.code] = room
                    restored += 1
                else:
                    entry.unlink(missing_ok=True)

        # Auto-migrate legacy single rooms.json next to the per-room directory if present.
        legacy = source.parent / 'rooms.json'
        if legacy.is_file():
            migrated = self._load_legacy_file(legacy, now_mono=now_mono, now_wall=now_wall)
            if migrated:
                source.mkdir(parents=True, exist_ok=True)
                for room in migrated:
                    if room.code not in self.rooms:
                        self.rooms[room.code] = room
                        self.write_room_file(
                            source, room.code, room.to_dict(now_mono=now_mono, now_wall=now_wall),
                        )
                        restored += 1
            try:
                legacy.unlink(missing_ok=True)
            except OSError:
                logging.exception('Failed to remove legacy state file %s after migration', legacy)
        return restored

    def get(self, code: str) -> Room:
        self.expire()
        room = self.rooms.get(code)
        if room is None:
            raise RoomError('roomMissing', '找不到这个房间，可能已经关闭。', 404)
        return room

    def list_public(self) -> list[dict]:
        self.expire()
        ordered = sorted(
            (room for room in self.rooms.values() if room.listed),
            key=lambda room: room.updated_at,
            reverse=True,
        )
        return [room.summary() for room in ordered]

    def create(self, data: dict) -> tuple[Room, Player]:
        player = Player(player_name(data.get('name')))
        limit = score_limit(data.get('limit', 200))
        capacity = seat_capacity(data.get('capacity', 3))
        penalty = throw_penalty(data.get('throwPenalty', DEFAULT_THROW_PENALTY))
        tracker = tracker_mode(data.get('trackerMode', DEFAULT_TRACKER_MODE))
        listed_flag = listed_option(data.get('listed', DEFAULT_LISTED))
        spectate_hands_flag = spectate_hands_option(data.get('spectateHands', DEFAULT_SPECTATE_HANDS))
        self.expire(force=len(self.rooms) >= MAX_ROOMS)
        if len(self.rooms) >= MAX_ROOMS:
            raise RoomError('roomsBusy', '目前房间已满，请稍后再试。', 503)
        while True:
            code = ''.join(secrets.choice(ROOM_ALPHABET) for _ in range(6))
            if code not in self.rooms:
                break
        room = Room(
            code, [player], limit, capacity=capacity,
            throw_penalty=penalty, tracker_mode=tracker,
            listed=listed_flag, spectate_hands=spectate_hands_flag,
        )
        self.rooms[code] = room
        return room, player

    def join(self, room: Room, data: dict) -> Player:
        if room.phase != 'lobby':
            raise RoomError('roomStarted', '牌局已开始，无法加入新座位。', 409)
        if len(room.players) >= room.capacity:
            raise RoomError('roomFull', '房间已满。', 409)
        name = player_name(data.get('name'))
        if name.casefold() in room.taken_names():
            raise RoomError('nameTaken', '这个昵称已被使用。', 409)
        player = Player(name)
        room.players.append(player)
        room.touch()
        return player

    def leave(self, room: Room, seat: int) -> None:
        if room.phase != 'lobby':
            raise RoomError('seatReserved', '牌局进行期间会保留你的座位。', 409)
        room.players.pop(seat)
        host = next((index for index, player in enumerate(room.players) if not player.computer), None)
        if host is None:
            self.rooms.pop(room.code, None)
            room.closed = True
            room.notify()
        else:
            if host:
                room.players.insert(0, room.players.pop(host))
            room.touch()
