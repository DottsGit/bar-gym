"""Persistent length-prefixed JSON-over-TCP IPC protocol for BarGymAI."""
from __future__ import annotations

import json
import socket
import struct
from typing import Any

MAX_PACKET_BYTES = 32 * 1024 * 1024
_LEN_STRUCT = struct.Struct('>I')


class ProtocolError(RuntimeError):
    """Raised when the IPC stream is malformed, truncated, or unauthenticated."""


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError('IPC socket closed by peer')
        buf.extend(chunk)
    return bytes(buf)


def send_message(sock: socket.socket, payload: dict[str, Any]) -> None:
    """Serialize ``payload`` as UTF-8 JSON with a 4-byte big-endian length prefix."""
    raw = json.dumps(payload, separators=(',', ':'), allow_nan=False).encode('utf-8')
    if len(raw) > MAX_PACKET_BYTES:
        raise ProtocolError(f'outgoing packet too large: {len(raw)} bytes')
    sock.sendall(_LEN_STRUCT.pack(len(raw)) + raw)


def recv_message(sock: socket.socket) -> dict[str, Any]:
    """Read one length-prefixed JSON object from ``sock``."""
    header = _recv_exact(sock, 4)
    (length,) = _LEN_STRUCT.unpack(header)
    if length > MAX_PACKET_BYTES:
        raise ProtocolError(f'incoming packet too large: {length} bytes')
    if length == 0:
        return {}
    raw = _recv_exact(sock, length)
    try:
        obj = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f'invalid JSON packet: {exc}') from exc
    if not isinstance(obj, dict):
        raise ProtocolError('expected JSON object packet')
    return obj


class TcpIpcServer:
    """Ephemeral localhost TCP listener for one Recoil engine session (1 or more BarGym AI seats)."""

    def __init__(self, host: str = '127.0.0.1', port: int = 0, backlog: int = 8) -> None:
        self.host = host
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(backlog)
        self.port: int = int(self._sock.getsockname()[1])

    def accept(self, timeout: float = 120.0) -> socket.socket:
        self._sock.settimeout(timeout)
        conn, _ = self._sock.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(timeout)
        return conn

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass

    def __enter__(self) -> 'TcpIpcServer':
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
