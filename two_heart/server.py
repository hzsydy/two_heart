from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
import re
import signal
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .logic.computer import BOT_ELOS
from .logic.game import GameError, RuleError, follow_suggestions
from .logic.rl_policy import get_rl_policy
from .rooms import (
    ROOM_ALPHABET, ROOM_TTL, Room, RoomError, Rooms, bot_level, compute_computer_move,
    listed_option, score_limit, seat_capacity, spectate_hands_option, throw_penalty, tracker_mode,
)


WEB_ROOT = Path(__file__).with_name('web')
ASSETS = {
    '/': ('index.html', 'text/html; charset=utf-8'),
    '/styles.css': ('styles.css', 'text/css; charset=utf-8'),
    '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
    '/i18n.js': ('i18n.js', 'text/javascript; charset=utf-8'),
}
ROOM_ROUTE = re.compile(rf'/api/rooms/([{ROOM_ALPHABET}]{{6}})(?:/([a-z]+(?:/[a-z]+)?))?')
SESSION_TOKEN = re.compile(r'Bearer ([A-Za-z0-9_-]{32})')
MAX_BODY = 4096
MAX_LONG_POLL_WAIT = 20.0


def _parse_wait(raw: str) -> float:
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        return 0.0
    if not (value > 0.0):
        return 0.0
    return min(value, MAX_LONG_POLL_WAIT)


class GameServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128

    def __init__(
        self,
        address: tuple[str, int],
        *,
        computer_delay: float = 0.7,
        state_path: str | Path | None = None,
        save_debounce: float = 1.5,
        save_max_delay: float = 5.0,
        ai_workers: int | None = None,
        room_ttl: float = ROOM_TTL,
    ):
        self.rooms = Rooms(ttl=room_ttl)
        # Lock ordering: acquire `self.lock` (room registry) BEFORE any `room.cond`, never the reverse.
        self.lock = threading.Lock()
        self.computer_delay = computer_delay
        self.state_path = Path(state_path) if state_path else None
        self.dir_store = bool(self.state_path is not None and Rooms.is_dir_store(self.state_path))
        self.save_debounce = save_debounce
        self.save_max_delay = save_max_delay
        if self.state_path is not None:
            restored = self.rooms.load(self.state_path)
            if restored:
                logging.info('Restored %d room(s) from %s', restored, self.state_path)
        self.assets = {
            route: ((WEB_ROOT / filename).read_bytes(), media_type)
            for route, (filename, media_type) in ASSETS.items()
        }

        self._stopping = threading.Event()
        self._closed = False
        self._ai_cond = threading.Condition()
        self._ai_in_flight: set[str] = set()
        worker_count = ai_workers if ai_workers is not None else max(1, min(2, os.cpu_count() or 1))
        self._ai_pool = ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix='two-heart-ai')
        self._ai_thread = threading.Thread(target=self._ai_scheduler_loop, name='two-heart-ai-sched', daemon=True)

        self._save_cond = threading.Condition()
        self._dirty_rooms: set[str] = set()
        self._deleted_rooms: set[str] = set()
        self._dirty_since = 0.0
        self._last_dirty = 0.0
        self._save_thread: threading.Thread | None = None

        super().__init__(address, GameHandler)

        self._ai_thread.start()
        if self.state_path is not None:
            self._save_thread = threading.Thread(target=self._save_loop, name='two-heart-save', daemon=True)
            self._save_thread.start()
        # Warm up RL policy weights in the background so the first bot move has no cold-start stall.
        threading.Thread(target=self._warmup_policy, name='two-heart-warmup', daemon=True).start()

    @staticmethod
    def _warmup_policy() -> None:
        try:
            get_rl_policy()
        except Exception:
            logging.exception('Failed to warm up RL policy')

    def _expire_rooms_locked(self, *, force: bool = False) -> list[Room]:
        removed = self.rooms.expire(force=force)
        if removed:
            for room in removed:
                self.mark_deleted(room.code)
        return removed

    def get_room(self, code: str) -> Room:
        with self.lock:
            self._expire_rooms_locked()
            room = self.rooms.rooms.get(code)
            if room is None:
                raise RoomError('roomMissing', '找不到这个房间，可能已经关闭。', 404)
            return room

    def list_rooms(self) -> list[dict]:
        with self.lock:
            self._expire_rooms_locked()
            rooms = list(self.rooms.rooms.values())
        entries: list[tuple[float, dict]] = []
        for room in rooms:
            with room.cond:
                if not room.closed and room.listed:
                    entries.append((room.updated_at, room.summary()))
        entries.sort(key=lambda item: item[0], reverse=True)
        return [summary for _, summary in entries]

    def build_snapshot(self) -> dict:
        with self.lock:
            self._expire_rooms_locked(force=True)
            rooms = list(self.rooms.rooms.values())
        now_mono = time.monotonic()
        now_wall = time.time()
        serialized = []
        for room in rooms:
            with room.cond:
                if not room.closed:
                    serialized.append(room.to_dict(now_mono=now_mono, now_wall=now_wall))
        return {'version': 1, 'rooms': serialized}

    def save_state(self) -> None:
        if self.state_path is None:
            return
        try:
            if not self.dir_store:
                payload = self.build_snapshot()
                Rooms.write_snapshot(self.state_path, payload)
                return
            with self.lock:
                self._expire_rooms_locked(force=True)
                rooms = list(self.rooms.rooms.values())
                active_codes = set(self.rooms.rooms)
            self.state_path.mkdir(parents=True, exist_ok=True)
            now_mono = time.monotonic()
            now_wall = time.time()
            for room in rooms:
                with room.cond:
                    if room.closed:
                        continue
                    code = room.code
                    payload = room.to_dict(now_mono=now_mono, now_wall=now_wall)
                Rooms.write_room_file(self.state_path, code, payload)
            for existing in self.state_path.glob('*.json'):
                if existing.stem not in active_codes:
                    existing.unlink(missing_ok=True)
        except Exception:
            logging.exception('Failed to persist room state to %s', self.state_path)

    def _flush_pending(self, dirty_codes: set[str], deleted_codes: set[str]) -> None:
        if self.state_path is None:
            return
        if not self.dir_store:
            self.save_state()
            return
        try:
            if dirty_codes:
                self.state_path.mkdir(parents=True, exist_ok=True)
            now_mono = time.monotonic()
            now_wall = time.time()
            for code in dirty_codes:
                with self.lock:
                    room = self.rooms.rooms.get(code)
                if room is None:
                    deleted_codes.add(code)
                    continue
                with room.cond:
                    if room.closed:
                        deleted_codes.add(code)
                        continue
                    payload = room.to_dict(now_mono=now_mono, now_wall=now_wall)
                Rooms.write_room_file(self.state_path, code, payload)
            for code in deleted_codes:
                with self.lock:
                    still_exists = code in self.rooms.rooms
                if not still_exists:
                    Rooms.delete_room_file(self.state_path, code)
        except Exception:
            logging.exception('Failed to persist pending room updates to %s', self.state_path)

    def mark_dirty(self, code: str) -> None:
        if self.state_path is None:
            return
        now = time.monotonic()
        with self._save_cond:
            was_empty = not self._dirty_rooms and not self._deleted_rooms
            self._dirty_rooms.add(code)
            self._deleted_rooms.discard(code)
            if was_empty:
                self._dirty_since = now
            self._last_dirty = now
            self._save_cond.notify()

    def mark_deleted(self, code: str) -> None:
        if self.state_path is None:
            return
        now = time.monotonic()
        with self._save_cond:
            was_empty = not self._dirty_rooms and not self._deleted_rooms
            self._dirty_rooms.discard(code)
            self._deleted_rooms.add(code)
            if was_empty:
                self._dirty_since = now
            self._last_dirty = now
            self._save_cond.notify()

    def notify_ai(self) -> None:
        with self._ai_cond:
            self._ai_cond.notify()

    def _wake_all_waiters(self) -> None:
        with self.lock:
            rooms = list(self.rooms.rooms.values())
        for room in rooms:
            room.notify()
        with self._ai_cond:
            self._ai_cond.notify_all()
        with self._save_cond:
            self._save_cond.notify_all()

    def _save_loop(self) -> None:
        while True:
            with self._save_cond:
                while not (self._dirty_rooms or self._deleted_rooms) and not self._stopping.is_set():
                    self._save_cond.wait(timeout=5.0)
                if not (self._dirty_rooms or self._deleted_rooms) and self._stopping.is_set():
                    return
                if not self._stopping.is_set():
                    now = time.monotonic()
                    wait_debounce = self.save_debounce - (now - self._last_dirty)
                    wait_max = self.save_max_delay - (now - self._dirty_since)
                    wait_for = min(wait_debounce, wait_max)
                    if wait_for > 0:
                        self._save_cond.wait(timeout=wait_for)
                        continue
                dirty_codes = set(self._dirty_rooms)
                deleted_codes = set(self._deleted_rooms)
                self._dirty_rooms.clear()
                self._deleted_rooms.clear()
            self._flush_pending(dirty_codes, deleted_codes)

    def _ai_scheduler_loop(self) -> None:
        while not self._stopping.is_set():
            with self.lock:
                self._expire_rooms_locked()
                rooms = list(self.rooms.rooms.values())

            now = time.monotonic()
            next_wait: float | None = None
            dispatch: list[tuple[Room, dict]] = []

            for room in rooms:
                with self._ai_cond:
                    if room.code in self._ai_in_flight:
                        continue
                with room.cond:
                    if room.closed or not room.needs_computer():
                        continue
                    remaining = (room.updated_at + self.computer_delay) - now
                    if remaining <= 0.0:
                        plan = room.plan_computer_move()
                        if plan is not None:
                            with self._ai_cond:
                                if room.code not in self._ai_in_flight:
                                    self._ai_in_flight.add(room.code)
                                    dispatch.append((room, plan))
                    else:
                        if next_wait is None or remaining < next_wait:
                            next_wait = remaining

            for room, plan in dispatch:
                if self._stopping.is_set():
                    with self._ai_cond:
                        self._ai_in_flight.discard(room.code)
                    break
                try:
                    self._ai_pool.submit(self._run_ai_move, room, plan)
                except RuntimeError:
                    with self._ai_cond:
                        self._ai_in_flight.discard(room.code)
                    break

            with self._ai_cond:
                if self._stopping.is_set():
                    return
                timeout = 5.0 if next_wait is None else max(0.005, min(next_wait, 5.0))
                self._ai_cond.wait(timeout=timeout)

    def _run_ai_move(self, room: Room, plan: dict) -> None:
        changed = False
        try:
            result = compute_computer_move(plan)
            with room.cond:
                if not room.closed:
                    changed = room.apply_computer_move(plan, result)
                    if changed:
                        room.cond.notify_all()
        except Exception:
            logging.exception('Computer turn failed in room %s', room.code)
            with room.cond:
                if not room.closed:
                    room.updated_at = time.monotonic()
        finally:
            with self._ai_cond:
                self._ai_in_flight.discard(room.code)
                self._ai_cond.notify()
            if changed:
                self.mark_dirty(room.code)

    def service_actions(self) -> None:
        # AI turns and persistence run on dedicated background threads so the accept loop never stalls.
        pass

    def shutdown(self) -> None:
        self._stopping.set()
        self._wake_all_waiters()
        super().shutdown()

    def server_close(self) -> None:
        if not self._closed:
            self._closed = True
            self._stopping.set()
            self._wake_all_waiters()
            if self._ai_thread.is_alive():
                self._ai_thread.join(timeout=5.0)
            self._ai_pool.shutdown(wait=True)
            if self._save_thread is not None and self._save_thread.is_alive():
                self._save_thread.join(timeout=5.0)
            if self.state_path is not None:
                with self._save_cond:
                    dirty_codes = set(self._dirty_rooms)
                    deleted_codes = set(self._deleted_rooms)
                    self._dirty_rooms.clear()
                    self._deleted_rooms.clear()
                if dirty_codes or deleted_codes:
                    self._flush_pending(dirty_codes, deleted_codes)
        super().server_close()


class GameHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    server_version = 'TwoHeart'
    sys_version = ''
    timeout = 30

    def send_content(self, status: int, body: bytes, media_type: str) -> None:
        self.send_response(status)
        if status != HTTPStatus.NO_CONTENT:
            self.send_header('Content-Type', media_type)
            self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header(
            'Content-Security-Policy',
            "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
        )
        self.end_headers()
        if self.command != 'HEAD' and body:
            self.wfile.write(body)

    def send_json(self, status: int, data: dict | None = None) -> None:
        body = json.dumps(data, ensure_ascii=False, separators=(',', ':')).encode() if data is not None else b''
        self.send_content(status, body, 'application/json; charset=utf-8')

    def send_error_message(self, status: int, error: GameError) -> None:
        self.send_json(status, {'error': str(error), 'code': error.code, 'values': error.values})

    def input_json(self) -> dict:
        if self.headers.get_content_type() != 'application/json':
            raise RoomError('jsonRequired', '请求必须使用 JSON。', 415)
        try:
            length = int(self.headers.get('Content-Length', '0'))
        except ValueError as error:
            raise RoomError('invalidLength', '请求长度无效。') from error
        if not 0 < length <= MAX_BODY:
            raise RoomError('bodyTooLarge', '请求长度超出限制。', 413)
        try:
            data = json.loads(self.rfile.read(length))
        except (ValueError, RecursionError) as error:
            raise RoomError('invalidRequest', '请求格式无效。') from error
        if not isinstance(data, dict):
            raise RoomError('invalidRequest', '请求格式无效。')
        return data

    def token(self) -> str:
        match = SESSION_TOKEN.fullmatch(self.headers.get('Authorization', ''))
        if not match:
            raise RoomError('joinFirst', '请先加入房间。', 401)
        return match[1]

    def suggestions(self, code: str, token: str) -> dict:
        room = self.server.get_room(code)
        with room.cond:
            if room.closed:
                raise RoomError('roomMissing', '找不到这个房间，可能已经关闭。', 404)
            seat = room.seat_for(token)
            room.mark_seen()
            if room.phase != 'play' or room.turn != seat or room.players[seat].autoplay:
                raise RoomError('staleTurn', '牌桌已更新，请按当前回合出牌。', 409)
            revision = room.turn_revision
            if not room.plays:
                return {'turnRevision': revision, 'options': [room.hint(seat)]}
            hand = room.players[seat].hand.copy()
            plays = room.plays.copy()
        return {'turnRevision': revision, 'options': follow_suggestions(hand, plays)}

    def poll_room_view(self, code: str, *, token: str | None, after: str, wait: float) -> dict | None:
        room = self.server.get_room(code)
        deadline = time.monotonic() + wait if wait > 0.0 else 0.0
        with room.cond:
            if room.closed:
                raise RoomError('roomMissing', '找不到这个房间，可能已经关闭。', 404)
            seat = room.seat_for(token) if token is not None else None
            room.mark_seen()
            if after and after == str(room.revision) and wait > 0.0:
                while (
                    not room.closed
                    and not self.server._stopping.is_set()
                    and after == str(room.revision)
                ):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    room.cond.wait(timeout=remaining)
                if room.closed:
                    raise RoomError('roomMissing', '找不到这个房间，可能已经关闭。', 404)
                if token is not None:
                    seat = room.seat_for(token)
                room.mark_seen()
            return None if after == str(room.revision) else room.view(seat)

    def do_GET(self) -> None:
        try:
            url = urlsplit(self.path)
            if url.path in self.server.assets:
                body, media_type = self.server.assets[url.path]
                self.send_content(200, body, media_type)
                return
            if url.path == '/healthz':
                self.send_json(200, {'status': 'ok'})
                return
            if url.path == '/api/info':
                policy = get_rl_policy()
                if policy is not None:
                    meta = policy.meta or {}
                    ai_info = {
                        'mode': 'rl',
                        'version': meta.get('version') or ('RL v3.0' if meta.get('_format') == 'THW3' else 'RL v2.1'),
                        'iter': meta.get('iter'),
                        'games': meta.get('total_games'),
                        'elo': BOT_ELOS['hard'],
                        'botElos': dict(BOT_ELOS),
                        'seats': meta.get('seats', [3, 4, 5, 6, 7]),
                    }
                else:
                    ai_info = {'mode': 'heuristic', 'version': 'Heuristic v1', 'botElos': dict(BOT_ELOS)}
                self.send_json(200, {'ai': ai_info})
                return
            if url.path == '/api/rooms':
                listing = self.server.list_rooms()
                self.send_json(200, {'rooms': listing})
                return
            match = ROOM_ROUTE.fullmatch(url.path)
            if not match or match[2] not in (None, 'history', 'suggest', 'spectate', 'spectate/history'):
                raise RoomError('pageMissing', '页面不存在。', 404)
            query = parse_qs(url.query)
            after = query.get('after', [''])[0]
            wait = _parse_wait(query.get('wait', [''])[0])
            if match[2] in ('spectate', 'spectate/history'):
                if match[2] == 'spectate/history':
                    room = self.server.get_room(match[1])
                    with room.cond:
                        if room.closed:
                            raise RoomError('roomMissing', '找不到这个房间，可能已经关闭。', 404)
                        room.mark_seen()
                        view = room.history_view()
                else:
                    view = self.poll_room_view(match[1], token=None, after=after, wait=wait)
                self.send_json(200 if view is not None else 204, view)
                return
            token = self.token()
            if match[2] == 'suggest':
                self.send_json(200, self.suggestions(match[1], token))
                return
            if match[2] == 'history':
                room = self.server.get_room(match[1])
                with room.cond:
                    if room.closed:
                        raise RoomError('roomMissing', '找不到这个房间，可能已经关闭。', 404)
                    room.seat_for(token)
                    room.mark_seen()
                    view = room.history_view()
            else:
                view = self.poll_room_view(match[1], token=token, after=after, wait=wait)
            self.send_json(200 if view is not None else 204, view)
        except RoomError as error:
            self.send_error_message(error.status, error)
        except ValueError:
            self.send_error_message(400, RoomError('invalidAddress', '请求地址无效。'))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    do_HEAD = do_GET

    def do_POST(self) -> None:
        try:
            path = urlsplit(self.path).path
            data = self.input_json()
            response, affected_code, deleted = self.apply_action(path, data)
            if deleted:
                self.server.mark_deleted(affected_code)
            else:
                self.server.mark_dirty(affected_code)
            self.send_json(200 if response is not None else 204, response)
        except RoomError as error:
            self.send_error_message(error.status, error)
        except RuleError as error:
            self.send_error_message(422, error)
        except ValueError:
            self.send_error_message(400, RoomError('invalidAddress', '请求地址无效。'))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def apply_action(self, path: str, data: dict) -> tuple[dict | None, str, bool]:
        rooms = self.server.rooms
        if path == '/api/rooms':
            with self.server.lock:
                self.server._expire_rooms_locked(force=len(rooms.rooms) >= 256)
                room, player = rooms.create(data)
                return {'token': player.token, 'state': room.view(0)}, room.code, False
        match = ROOM_ROUTE.fullmatch(path)
        if not match or match[2] is None:
            raise RoomError('actionMissing', '操作不存在。', 404)
        code = match[1]
        action = match[2]
        if action == 'leave':
            token = self.token()
            with self.server.lock:
                self.server._expire_rooms_locked()
                room = rooms.rooms.get(code)
                if room is None:
                    raise RoomError('roomMissing', '找不到这个房间，可能已经关闭。', 404)
                with room.cond:
                    if room.closed:
                        raise RoomError('roomMissing', '找不到这个房间，可能已经关闭。', 404)
                    seat = room.seat_for(token)
                    rooms.leave(room, seat)
                    closed = room.closed
                    room.cond.notify_all()
            return None, code, closed

        room = self.server.get_room(code)
        should_notify_ai = False
        with room.cond:
            if room.closed:
                raise RoomError('roomMissing', '找不到这个房间，可能已经关闭。', 404)
            if action == 'join':
                player = rooms.join(room, data)
                room.cond.notify_all()
                return {'token': player.token, 'state': room.view(len(room.players) - 1)}, code, False
            seat = room.seat_for(self.token())
            if action == 'start':
                raw_penalty = data.get('throwPenalty')
                raw_tracker = data.get('trackerMode')
                raw_listed = data.get('listed')
                raw_spectate_hands = data.get('spectateHands')
                room.start(
                    seat,
                    score_limit(data.get('limit', room.limit)),
                    fill=data.get('fill') is True,
                    throw_penalty_value=throw_penalty(raw_penalty) if raw_penalty is not None else None,
                    tracker_mode_value=tracker_mode(raw_tracker) if raw_tracker is not None else None,
                    listed_value=listed_option(raw_listed) if raw_listed is not None else None,
                    spectate_hands_value=spectate_hands_option(raw_spectate_hands) if raw_spectate_hands is not None else None,
                )
                should_notify_ai = room.needs_computer()
            elif action == 'settings':
                raw_penalty = data.get('throwPenalty')
                raw_tracker = data.get('trackerMode')
                raw_listed = data.get('listed')
                raw_spectate_hands = data.get('spectateHands')
                room.set_settings(
                    seat,
                    throw_penalty_value=throw_penalty(raw_penalty) if raw_penalty is not None else None,
                    tracker_mode_value=tracker_mode(raw_tracker) if raw_tracker is not None else None,
                    listed_value=listed_option(raw_listed) if raw_listed is not None else None,
                    spectate_hands_value=spectate_hands_option(raw_spectate_hands) if raw_spectate_hands is not None else None,
                )
            elif action == 'capacity':
                room.set_capacity(seat, seat_capacity(data.get('capacity')))
            elif action == 'addbot':
                raw_level = data.get('level')
                room.change_computers(
                    seat, add=True, level=bot_level(raw_level) if raw_level is not None else None,
                )
            elif action == 'removebot':
                room.change_computers(seat, add=False)
            elif action == 'autoplay':
                enabled = data.get('enabled')
                if type(enabled) is not bool:
                    raise RoomError('invalidAutoplay', '托管状态无效。')
                room.set_autoplay(seat, enabled)
                should_notify_ai = enabled and room.needs_computer()
            elif action in ('pass', 'play'):
                if room.players[seat].autoplay:
                    raise RoomError('autoplayActive', '请先取消托管。', 409)
                cards = data.get('cards')
                if not isinstance(cards, list) or len(cards) > 35 or any(type(card) is not int for card in cards):
                    raise RuleError('invalidCards', '牌的选择无效。')
                if action == 'pass':
                    room.submit_pass(seat, cards)
                else:
                    room.play(seat, cards, data.get('revision'))
                should_notify_ai = room.needs_computer()
            else:
                raise RoomError('actionMissing', '操作不存在。', 404)
            room.cond.notify_all()
            view = room.view(seat)
        if should_notify_ai:
            self.server.notify_ai()
        return view, code, False

    def log_request(self, code='-', size='-') -> None:
        if self.command in ('GET', 'HEAD') and self.path.startswith('/api/rooms/') and code == 204:
            return
        super().log_request(code, size)


def default_state_path() -> Path | None:
    explicit = os.environ.get('TWO_HEART_STATE_DIR') or os.environ.get('TWO_HEART_STATE_FILE')
    if explicit:
        return Path(explicit)
    state_dir = os.environ.get('STATE_DIRECTORY')
    if state_dir:
        return Path(state_dir.split(os.pathsep)[0]) / 'rooms'
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description='Run the Two Heart game server.')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', default=8787, type=int)
    parser.add_argument('--state-dir', '--state-file', dest='state_path', type=Path, default=default_state_path())
    args = parser.parse_args()
    with GameServer((args.host, args.port), state_path=args.state_path) as server:
        def _stop(_signum: int, _frame: object) -> None:
            threading.Thread(target=server.shutdown, daemon=True).start()

        if hasattr(signal, 'SIGTERM'):
            signal.signal(signal.SIGTERM, _stop)
        print(f'Two Heart is listening on http://{args.host}:{server.server_port}/', flush=True)
        try:
            server.serve_forever(poll_interval=0.5)
        except KeyboardInterrupt:
            pass
        finally:
            server.save_state()


if __name__ == '__main__':
    main()
