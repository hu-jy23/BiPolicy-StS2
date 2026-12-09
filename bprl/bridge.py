"""Authenticated loopback transport intended for an SSH reverse tunnel."""
from dataclasses import fields
import hashlib
import hmac
import json
import os
from pathlib import Path
import queue
import select
import socket
import struct
import threading
import time
import uuid

from sts2rl.bridge import MAX_FRAME, _connect, _recv_exact, encode, recv_frame

from . import checkpoint
from .rollout import Rollout

_HEADER = struct.Struct("<qqQ32s")
_REQUEST = struct.Struct("<qq")
_ACK = struct.Struct("<q")
_WINDOW = 64
_FIELDS = [field.name for field in fields(Rollout)]


class Bridge:
    def __init__(self, port, token, bundle, out, stop, wait_log=None):
        self.token, self.bundle = token, Path(bundle)
        self.out, self.stop = out, stop
        self.wait_log = wait_log
        self.socket = socket.socket()
        self.socket.bind(("127.0.0.1", port))
        self.socket.listen()
        self.socket.settimeout(1)
        self.port = self.socket.getsockname()[1]
        self.admit = threading.Lock()
        self.snapshot_lock = threading.Lock()
        self.snapshot = None
        self.acked = {}
        self.received_segments = self.received_rows = self.bad_frames = self.sent_bundles = 0
        self.replayed_frames = 0
        self.worker = threading.Thread(target=self._accept, daemon=True)
        self.worker.start()

    def _accept(self):
        while not self.stop.is_set():
            try:
                connection, _ = self.socket.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=self._serve, args=(connection,), daemon=True).start()

    def _serve(self, connection):
        with connection:
            try:
                connection.settimeout(45)
                if not hmac.compare_digest(_recv_exact(connection, 32), self.token):
                    return
                role = _recv_exact(connection, 1)
                while not self.stop.is_set():
                    if role == b"W":
                        self._send_pair(connection)
                    elif role == b"T":
                        self._receive_rollout(connection)
                    else:
                        raise ValueError("Unknown bridge request")
            except (ConnectionError, OSError):
                return
            except Exception as exc:
                self.bad_frames += 1
                print(f"Bridge rejected a message: {exc}", flush=True)

    def _send_pair(self, connection):
        have = _REQUEST.unpack(_recv_exact(connection, _REQUEST.size))
        # sts2rl/bridge.py:187–192 @ e1a0f3c. An open descriptor pins the
        # published inode even if a new bundle replaces the path during send.
        with self.snapshot_lock, self.bundle.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            # Cache by the opened inode. The path may have changed already.
            key = (opened.st_ino, opened.st_size, opened.st_mtime_ns)
            if self.snapshot is None or self.snapshot[0] != key:
                data = checkpoint.read(stream)
                current = (data["collector_epoch"], data["bundle_version"])
                stream.seek(0)
                payload = stream.read(MAX_FRAME + 1)
                if len(payload) > MAX_FRAME:
                    raise ValueError("Bundle exceeds the transport limit")
                self.snapshot = key, current, hashlib.sha256(payload).digest(), payload
            _, current, digest, payload = self.snapshot
        if current <= have:
            connection.sendall(_HEADER.pack(*current, 0, b""))
            return
        connection.sendall(_HEADER.pack(*current, len(payload), digest))
        # sendall's timeout covers a whole call. Make it an idle bound
        # per chunk so a healthy slow tunnel can transfer a full bundle.
        view = memoryview(payload)
        chunk_size = 1 << 20
        for offset in range(0, len(view), chunk_size):
            connection.sendall(view[offset:offset + chunk_size])
        self.sent_bundles += 1

    def _receive_rollout(self, connection):
        item, _ = recv_frame(connection)
        sender, seq, kind, rank, payload = item
        if type(sender) is not str or type(seq) is not int or seq < 0 or type(rank) is not int or rank < 100:
            raise ValueError("Invalid remote sender metadata")
        if kind == "rollout":
            payload = Rollout(**payload)
            if payload.rank != rank:
                raise ValueError("Conflicting remote actor ranks")
        elif kind == "actor_stats" and isinstance(payload, dict):
            pass
        elif kind not in {"engine_error", "load_error", "fatal", "lab", "explore"} or type(payload) is not str:
            raise ValueError("Invalid remote message")
        with self.admit:
            last = self.acked.get(sender, -1)
            if seq > last + 1:
                raise ValueError("Unexpected remote sequence gap")
            if seq == last + 1:
                admission_start = time.monotonic()
                while not self.stop.is_set():
                    try:
                        self.out.put((kind, rank, payload), timeout=.25)
                        break
                    except queue.Full:
                        continue
                if self.stop.is_set():
                    return
                self.acked[sender] = seq
                elapsed = time.monotonic() - admission_start
                if self.wait_log and elapsed >= .005:
                    self.wait_log({"end": time.time(), "seconds": elapsed})
                if kind == "rollout":
                    self.received_segments += 1
                    self.received_rows += len(payload.frames)
            else:
                self.replayed_frames += 1
            # The queue admission and remembered sequence are protected by
            # the same lock. A lost acknowledgment can only cause a replay.
            through = self.acked[sender]
        connection.sendall(_ACK.pack(through))

    def stats(self):
        # Collection can be backpressured while the learner reports an update.
        # Avoid taking the inbound admission lock on the reporting path.
        return {key: getattr(self, key) for key in ("received_segments", "received_rows", "bad_frames", "sent_bundles", "replayed_frames")}

    def close(self):
        self.socket.close()
        self.worker.join(timeout=2)


def receive_pair(connection, path, config, have, trace=None):
    start = time.monotonic()
    connection.sendall(_REQUEST.pack(*have))
    epoch, version, size, digest = _HEADER.unpack(_recv_exact(connection, _HEADER.size))
    if not size:
        if trace is not None:
            trace.write(json.dumps({"event": "poll", "time": time.time(), "seconds": time.monotonic() - start}) + "\n")
        return have
    if size > MAX_FRAME or (epoch, version) <= have:
        raise ValueError("Remote bundle version/size rejected")
    header_seconds = time.monotonic() - start
    payload = _recv_exact(connection, size)
    downloaded = time.monotonic()
    if not hmac.compare_digest(hashlib.sha256(payload).digest(), digest):
        raise ValueError("Remote bundle digest mismatch")

    def verify(temp):
        data = checkpoint.validate_bundle(checkpoint.read(temp), config)
        if (data["collector_epoch"], data["bundle_version"]) != (epoch, version):
            raise ValueError("Remote bundle's inner and outer versions differ")

    checkpoint.atomic_write(path, lambda stream: stream.write(payload), verify)
    if trace is not None:
        trace.write(json.dumps({"event": "bundle", "time": time.time(), "epoch": epoch, "version": version,
                                "bytes": size, "header_seconds": header_seconds,
                                "seconds": downloaded - start, "verify_seconds": time.monotonic() - downloaded}) + "\n")
    return epoch, version


def pull(port, token, weights, config, stop, out, trace=None):
    have = (-1, -1)
    while not stop.is_set():
        try:
            with _connect("127.0.0.1", port, token, b"W") as connection:
                connection.settimeout(45)
                while not stop.is_set():
                    have = receive_pair(connection, weights, config, have, trace)
                    stop.wait(1)
        except (ConnectionError, OSError):
            stop.wait(2)
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            try:
                out.put(("load_error", 100, f"Remote bundle rejected: {exc}"), timeout=1)
            except queue.Full:
                print(f"Remote bundle rejected: {exc}", flush=True)
            stop.wait(2)


def push(port, token, out, stop, trace=None):
    sender, next_seq, confirmed = uuid.uuid4().hex, 0, -1
    pending = {}

    def acknowledge(connection):
        nonlocal confirmed
        through, = _ACK.unpack(_recv_exact(connection, _ACK.size))
        if not confirmed <= through < next_seq:
            raise ValueError("Remote bridge acknowledged an invalid sequence")
        received = time.monotonic()
        for seq in range(confirmed + 1, through + 1):
            payload, sent = pending.pop(seq)
            if trace is not None:
                trace.write(json.dumps({"event": "ack", "time": time.time(), "seq": seq,
                                        "bytes": len(payload), "seconds": received - sent}) + "\n")
        confirmed = through

    while not stop.is_set():
        try:
            with _connect("127.0.0.1", port, token, b"T") as connection:
                connection.settimeout(45)
                # Replay the entire unconfirmed suffix in order. The bridge
                # may have admitted some of it before the socket broke.
                cursor = confirmed + 1
                while not stop.is_set():
                    if pending and select.select([connection], [], [], 0)[0]:
                        acknowledge(connection)
                    cursor = max(cursor, confirmed + 1)
                    if cursor < next_seq:
                        packet, _ = pending[cursor]
                        pending[cursor] = packet, time.monotonic()
                        started = time.monotonic()
                        try:
                            connection.sendall(packet)
                        finally:
                            elapsed = time.monotonic() - started
                            if trace is not None and elapsed >= .005:
                                trace.write(json.dumps({"event": "send_wait", "time": time.time(), "seconds": elapsed}) + "\n")
                        cursor += 1
                    elif len(pending) >= _WINDOW:
                        began = time.monotonic()
                        try:
                            acknowledge(connection)
                        finally:
                            elapsed = time.monotonic() - began
                            if trace is not None and elapsed >= .005:
                                trace.write(json.dumps({"event": "window_wait", "time": time.time(), "seconds": elapsed}) + "\n")
                    else:
                        try:
                            kind, rank, payload = out.get(timeout=.02 if pending else .5)
                        except queue.Empty:
                            continue
                        if kind == "rollout":
                            payload = {key: getattr(payload, key) for key in _FIELDS}
                        pending[next_seq] = encode((sender, next_seq, kind, rank, payload)), None
                        next_seq += 1
        except (ConnectionError, OSError):
            stop.wait(2)
