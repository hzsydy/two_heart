from __future__ import annotations

import argparse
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

from .logic.game import GameError, RuleError, follow_suggestions
from .logic.rl_policy import get_rl_policy
from .rooms import ROOM_ALPHABET, RoomError, Rooms, bot_level, score_limit, seat_capacity


WEB_ROOT = Path(__file__).with_name('web')
ASSETS = {
    '/': ('index.html', 'text/html; charset=utf-8'),
    '/styles.css': ('styles.css', 'text/css; charset=utf-8'),
    '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
    '/i18n.js': ('i18n.js', 'text/javascript; charset=utf-8'),
}
ROOM_ROUTE = re.compile(rf'/api/rooms/([{ROOM_ALPHABET}]{{6}})(?:/([a-z]+))?')
SESSION_TOKEN = re.compile(r'Bearer ([A-Za-z0-9_-]{32})')
MAX_BODY = 4096


class GameServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        *,
        computer_delay: float = 0.7,
        state_path: str | Path | None = None,
    ):
        self.rooms = Rooms()
        self.lock = threading.Lock()
        self.computer_delay = computer_delay
        self.state_path = Path(state_path) if state_path else None
        if self.state_path is not None:
            restored = self.rooms.load(self.state_path)
            if restored:
                logging.info('Restored %d room(s) from %s', restored, self.state_path)
        self.assets = {
            route: ((WEB_ROOT / filename).read_bytes(), media_type)
            for route, (filename, media_type) in ASSETS.items()
        }
        super().__init__(address, GameHandler)

    def save_state(self) -> None:
        if self.state_path is None:
            return
        try:
            self.rooms.save(self.state_path)
        except Exception:
            logging.exception('Failed to persist room state to %s', self.state_path)

    def service_actions(self) -> None:
        with self.lock:
            now = time.monotonic()
            changed = False
            for room in self.rooms.rooms.values():
                if now - room.updated_at >= self.computer_delay:
                    before = room.revision
                    try:
                        room.advance_computer()
                        changed |= room.revision != before
                    except Exception:
                        logging.exception('Computer turn failed in room %s', room.code)
                        room.updated_at = now
            if changed:
                self.save_state()


class GameHandler(BaseHTTPRequestHandler):
    server_version = 'TwoHeart'
    sys_version = ''
    timeout = 10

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
        with self.server.lock:
            room = self.server.rooms.get(code)
            seat = room.seat_for(token)
            if room.phase != 'play' or room.turn != seat or room.players[seat].autoplay:
                raise RoomError('staleTurn', '牌桌已更新，请按当前回合出牌。', 409)
            revision = room.turn_revision
            if not room.plays:
                return {'turnRevision': revision, 'options': [room.hint(seat)]}
            hand = room.players[seat].hand.copy()
            plays = room.plays.copy()
        return {'turnRevision': revision, 'options': follow_suggestions(hand, plays)}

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
                        'elo': meta.get('elo'),
                        'seats': meta.get('seats', [3, 4, 5, 6, 7]),
                    }
                else:
                    ai_info = {'mode': 'heuristic', 'version': 'Heuristic v1'}
                self.send_json(200, {'ai': ai_info})
                return
            match = ROOM_ROUTE.fullmatch(url.path)
            if not match or match[2] not in (None, 'history', 'suggest'):
                raise RoomError('pageMissing', '页面不存在。', 404)
            token = self.token()
            if match[2] == 'suggest':
                self.send_json(200, self.suggestions(match[1], token))
                return
            after = parse_qs(url.query).get('after', [''])[0]
            with self.server.lock:
                room = self.server.rooms.get(match[1])
                seat = room.seat_for(token)
                if match[2] == 'history':
                    view = room.history_view()
                else:
                    view = None if after == str(room.revision) else room.view(seat)
            self.send_json(200 if view is not None else 204, view)
        except RoomError as error:
            self.send_error_message(error.status, error)
        except ValueError:
            self.send_error_message(400, RoomError('invalidAddress', '请求地址无效。'))
        except (BrokenPipeError, ConnectionResetError):
            pass

    do_HEAD = do_GET

    def do_POST(self) -> None:
        try:
            path = urlsplit(self.path).path
            data = self.input_json()
            with self.server.lock:
                response = self.apply_action(path, data)
                self.server.save_state()
            self.send_json(200 if response is not None else 204, response)
        except RoomError as error:
            self.send_error_message(error.status, error)
        except RuleError as error:
            self.send_error_message(422, error)
        except ValueError:
            self.send_error_message(400, RoomError('invalidAddress', '请求地址无效。'))
        except (BrokenPipeError, ConnectionResetError):
            pass

    def apply_action(self, path: str, data: dict) -> dict | None:
        rooms = self.server.rooms
        if path == '/api/rooms':
            room, player = rooms.create(data)
            return {'token': player.token, 'state': room.view(0)}
        match = ROOM_ROUTE.fullmatch(path)
        if not match or match[2] is None:
            raise RoomError('actionMissing', '操作不存在。', 404)
        room = rooms.get(match[1])
        action = match[2]
        if action == 'join':
            player = rooms.join(room, data)
            return {'token': player.token, 'state': room.view(len(room.players) - 1)}
        seat = room.seat_for(self.token())
        if action == 'leave':
            rooms.leave(room, seat)
            return None
        if action == 'start':
            room.start(seat, score_limit(data.get('limit', room.limit)), fill=data.get('fill') is True)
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
        else:
            raise RoomError('actionMissing', '操作不存在。', 404)
        return room.view(seat)

    def log_request(self, code='-', size='-') -> None:
        if self.command in ('GET', 'HEAD') and self.path.startswith('/api/rooms/') and code == 204:
            return
        super().log_request(code, size)


def default_state_path() -> Path | None:
    explicit = os.environ.get('TWO_HEART_STATE_FILE')
    if explicit:
        return Path(explicit)
    state_dir = os.environ.get('STATE_DIRECTORY')
    if state_dir:
        return Path(state_dir.split(os.pathsep)[0]) / 'rooms.json'
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description='Run the Two Heart game server.')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', default=8787, type=int)
    parser.add_argument('--state-file', type=Path, default=default_state_path())
    args = parser.parse_args()
    with GameServer((args.host, args.port), state_path=args.state_file) as server:
        def _stop(_signum: int, _frame: object) -> None:
            threading.Thread(target=server.shutdown, daemon=True).start()

        if hasattr(signal, 'SIGTERM'):
            signal.signal(signal.SIGTERM, _stop)
        print(f'Two Heart is listening on http://{args.host}:{server.server_port}/', flush=True)
        try:
            server.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            pass
        finally:
            with server.lock:
                server.save_state()


if __name__ == '__main__':
    main()
