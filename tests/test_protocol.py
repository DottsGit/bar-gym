"""Unit tests for bar_gym.protocol length-prefixed TCP JSON framing."""
import socket
import threading

import pytest

from bar_gym.protocol import ProtocolError, TcpIpcServer, recv_message, send_message


def test_roundtrip_messages():
    with TcpIpcServer() as srv:
        received = []

        def client():
            with socket.create_connection(('127.0.0.1', srv.port), timeout=5.0) as c:
                send_message(c, {'type': 'hello', 'token': 'abc', 'team': 0})
                received.append(recv_message(c))

        t = threading.Thread(target=client)
        t.start()
        conn = srv.accept(timeout=5.0)
        try:
            hello = recv_message(conn)
            assert hello == {'type': 'hello', 'token': 'abc', 'team': 0}
            send_message(conn, {'type': 'welcome', 'cadence': 15})
        finally:
            conn.close()
        t.join(timeout=5.0)
        assert received == [{'type': 'welcome', 'cadence': 15}]


def test_eof_and_nan_rejection():
    with TcpIpcServer() as srv:
        def client():
            with socket.create_connection(('127.0.0.1', srv.port), timeout=5.0) as c:
                pass  # close immediately

        t = threading.Thread(target=client)
        t.start()
        conn = srv.accept(timeout=5.0)
        try:
            with pytest.raises(EOFError):
                recv_message(conn)
        finally:
            conn.close()
        t.join(timeout=5.0)

    with TcpIpcServer() as srv:
        with socket.create_connection(('127.0.0.1', srv.port), timeout=5.0) as c:
            with pytest.raises(ValueError):
                send_message(c, {'x': float('nan')})


def test_invalid_json_raises_protocol_error():
    with TcpIpcServer() as srv:
        def client():
            with socket.create_connection(('127.0.0.1', srv.port), timeout=5.0) as c:
                c.sendall(b'\x00\x00\x00\x05[1,2]')

        t = threading.Thread(target=client)
        t.start()
        conn = srv.accept(timeout=5.0)
        try:
            with pytest.raises(ProtocolError):
                recv_message(conn)
        finally:
            conn.close()
        t.join(timeout=5.0)
