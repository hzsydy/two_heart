from __future__ import annotations

import json
import logging
import os
import secrets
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
ROOM_TTL = 24 * 60 * 60
MAX_ROOMS = 256
MAX_HISTORY = 100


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
    updated_at: float = field(default_factory=time.monotonic)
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

    def __post_init__(self) -> None:
        self.turn_revision = self.revision

    def touch(self) -> None:
        self.updated_at = time.monotonic()
        self.revision += 1
        self.turn_revision = self.revision

    def set_autoplay(self, seat: int, enabled: bool) -> None:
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

    def start(self, seat: int, limit: int, *, fill: bool = False) -> None:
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
            player.added = 0
        self.phase = 'pass'
        self.turn = None
        self.touch()

    def open_trick(self) -> None:
        self.phase = 'play'
        self.turn = next(seat for seat, player in enumerate(self.players) if CLUB_TWO in player.hand)
        self.play(self.turn, [CLUB_TWO], self.revision)

    @property
    def pass_offset(self) -> int:
        return (self.round - 1) % (self.capacity - 1) + 1 if self.round else 0

    def receive_from(self, seat: int) -> int:
        return (seat - self.pass_offset) % self.capacity

    def submit_pass(self, seat: int, cards: list[int]) -> None:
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
            self.open_trick()
        else:
            self.touch()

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
                    self.challenge = {
                        'seat': seat, 'by': other_seat, 'shows': smaller, 'forced': forced,
                    }
                    return [forced]
        return cards

    def play(self, seat: int, cards: list[int], revision: int) -> None:
        if (self.phase != 'play' or self.turn != seat or type(revision) is not int
                or not self.turn_revision <= revision <= self.revision):
            raise RoomError('staleTurn', '牌桌已更新，请按当前回合出牌。', 409)
        player = self.players[seat]
        self.check_cards(player, cards)
        if self.plays:
            validate_follow(player.hand, cards, self.plays[0]['cards'])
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
        self.touch()

    def finish_round(self) -> None:
        self.shooter = next(
            (seat for seat, player in enumerate(self.players) if player.score >= 50), None,
        )
        for seat, player in enumerate(self.players):
            if self.shooter is None:
                player.added = player.score
            else:
                player.added = 0 if seat == self.shooter else 52
            player.total += player.added
            player.hand = []
            player.autoplay = False
        self.turn = None
        self.phase = (
            'match_end' if any(player.total >= self.limit for player in self.players) else 'round_end'
        )

    def advance_computer(self) -> None:
        if self.phase == 'pass':
            for seat, player in enumerate(self.players):
                if player.automated and player.passed is None:
                    level = (player.bot_level or DEFAULT_BOT_LEVEL) if player.computer else DEFAULT_BOT_LEVEL
                    self.submit_pass(
                        seat,
                        computer_pass(
                            player.hand,
                            seat_count=len(self.players),
                            pass_offset=self.pass_offset,
                            level=level,
                        ),
                    )
        elif self.phase == 'play' and self.players[self.turn].automated:
            seat = self.turn
            player = self.players[seat]
            level = (player.bot_level or DEFAULT_BOT_LEVEL) if player.computer else DEFAULT_BOT_LEVEL
            recipient = (seat + self.pass_offset) % len(self.players)
            source = self.players[self.receive_from(seat)] if self.round else None
            cards = computer_play(
                player.hand, self.plays,
                first=self.trick_number == 1, hearts_broken=self.hearts_broken,
                last=len(self.plays) + 1 == len(self.players),
                seat_count=len(self.players),
                tricks=(trick['plays'] for trick in self.history if trick['round'] == self.round),
                seat=seat, passed=(recipient, player.passed) if player.passed else None,
                round_scores=[other.score for other in self.players],
                pass_offset=self.pass_offset,
                received=source.passed if source and source.passed else None,
                level=level,
            )
            self.play(seat, cards, self.revision)

    def hint(self, seat: int) -> list[int]:
        if self.phase != 'play' or self.turn != seat:
            return []
        hand = self.players[seat].hand
        if self.plays:
            return follow_hint(hand, self.plays[0]['cards'])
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

    def view(self, seat: int) -> dict:
        def cards_view(cards: list[int]) -> list[dict]:
            return [card_view(card) for card in cards]

        last = self.last_trick
        challenge = self.challenge
        player = self.players[seat]
        return {
            'code': self.code, 'revision': self.revision, 'turnRevision': self.turn_revision,
            'phase': self.phase, 'you': seat,
            'capacity': self.capacity, 'limit': self.limit, 'round': self.round,
            'passOffset': self.pass_offset,
            'trickNumber': self.trick_number, 'turn': self.turn,
            'historyVersion': self.history_version,
            'heartsBroken': self.hearts_broken, 'shooter': self.shooter, 'earlyEnd': self.early_end,
            'players': [
                {
                    'name': other.name, 'count': len(other.hand), 'passed': other.passed is not None,
                    'score': other.score, 'total': other.total, 'added': other.added,
                    'computer': other.computer, 'computerNumber': other.computer_number,
                    'botLevel': other.bot_level,
                    'autoplay': other.autoplay,
                }
                for other in self.players
            ],
            'hand': cards_view(player.hand), 'hint': self.hint(seat), 'passed': player.passed,
            'remaining': self.remaining_cards(),
            'receiveFrom': self.receive_from(seat) if player.passed is not None else None,
            'received': cards_view(self.players[self.receive_from(seat)].passed)
            if player.passed is not None and self.phase == 'play' and self.trick_number == 1 else [],
            'plays': plays_view(self.plays),
            'lastTrick': trick_view(last) if last else None,
            'challenge': {
                **challenge, 'shows': cards_view(challenge['shows']), 'forced': card_view(challenge['forced']),
            } if challenge else None,
        }

    def history_view(self) -> dict:
        return {
            'version': self.history_version,
            'entries': [trick_view(trick) for trick in reversed(self.history)],
        }

    def to_dict(self, *, now_mono: float, now_wall: float) -> dict:
        age = max(0.0, now_mono - self.updated_at)
        return {
            'code': self.code,
            'players': [player.to_dict() for player in self.players],
            'limit': self.limit,
            'capacity': self.capacity,
            'updated_at_wall': now_wall - age,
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
        age = max(0.0, now_wall - float(data.get('updated_at_wall', now_wall)))
        room = cls(
            code=data['code'],
            players=[Player.from_dict(p) for p in data['players']],
            limit=int(data['limit']),
            capacity=int(data.get('capacity', 3)),
            updated_at=now_mono - age,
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


class Rooms:
    def __init__(self) -> None:
        self.rooms: dict[str, Room] = {}

    def expire(self) -> None:
        cutoff = time.monotonic() - ROOM_TTL
        for code in [code for code, room in self.rooms.items() if room.updated_at < cutoff]:
            del self.rooms[code]

    def save(self, path: str | Path) -> None:
        self.expire()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        now_mono = time.monotonic()
        now_wall = time.time()
        payload = {
            'version': 1,
            'rooms': [
                room.to_dict(now_mono=now_mono, now_wall=now_wall)
                for room in self.rooms.values()
            ],
        }
        tmp = target.with_name(f'{target.name}.tmp.{os.getpid()}')
        with tmp.open('w', encoding='utf-8') as handle:
            json.dump(payload, handle, ensure_ascii=False, separators=(',', ':'))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)

    def load(self, path: str | Path) -> int:
        source = Path(path)
        if not source.is_file():
            return 0
        try:
            data = json.loads(source.read_text(encoding='utf-8'))
            now_mono = time.monotonic()
            now_wall = time.time()
            restored = 0
            for item in data.get('rooms', []):
                room = Room.from_dict(item, now_mono=now_mono, now_wall=now_wall)
                if now_mono - room.updated_at < ROOM_TTL:
                    self.rooms[room.code] = room
                    restored += 1
            return restored
        except Exception:
            logging.exception('Failed to load persisted rooms from %s', source)
            return 0

    def get(self, code: str) -> Room:
        self.expire()
        room = self.rooms.get(code)
        if room is None:
            raise RoomError('roomMissing', '找不到这个房间，可能已经关闭。', 404)
        return room

    def create(self, data: dict) -> tuple[Room, Player]:
        player = Player(player_name(data.get('name')))
        limit = score_limit(data.get('limit', 200))
        capacity = seat_capacity(data.get('capacity', 3))
        self.expire()
        if len(self.rooms) >= MAX_ROOMS:
            raise RoomError('roomsBusy', '目前房间已满，请稍后再试。', 503)
        while True:
            code = ''.join(secrets.choice(ROOM_ALPHABET) for _ in range(6))
            if code not in self.rooms:
                break
        room = Room(code, [player], limit, capacity=capacity)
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
            del self.rooms[room.code]
        else:
            if host:
                room.players.insert(0, room.players.pop(host))
            room.touch()
