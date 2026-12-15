"""Private helper for the explicit timing=tcp observer; no network or DB calls."""
import ctypes
import ipaddress
import math
import os
import socket
import time


INTERVAL = 5.0
STATES = {1: 'closed', 2: 'listen', 3: 'syn_sent', 4: 'syn_received',
          5: 'established', 6: 'fin_wait_1', 7: 'fin_wait_2', 8: 'close_wait',
          9: 'closing', 10: 'last_ack', 11: 'time_wait', 12: 'delete_tcb'}


class IdentityEnded(Exception):
    pass


def tcp_reader():
    """OWNER_MODULE is required: psutil and GetTcpTable2 omit creation times.

    Only read the owner table, never call the module/path lookup API. Buffers are
    reused and each family is read once per cycle (one resize retry if needed).
    """
    u32, u64 = ctypes.c_uint32, ctypes.c_uint64

    class Row4(ctypes.Structure):
        _fields_ = [(name, u32) for name in ('state', 'local', 'local_port', 'remote',
                                            'remote_port', 'pid')] + [
            ('created', ctypes.c_int64), ('module', u64 * 16)]

    class Row6(ctypes.Structure):
        _fields_ = [('local', ctypes.c_ubyte * 16), ('local_scope', u32),
                    ('local_port', u32), ('remote', ctypes.c_ubyte * 16),
                    ('remote_scope', u32), ('remote_port', u32), ('state', u32),
                    ('pid', u32), ('created', ctypes.c_int64), ('module', u64 * 16)]

    api = ctypes.WinDLL('iphlpapi', use_last_error=True).GetExtendedTcpTable
    api.argtypes = [ctypes.c_void_p, ctypes.POINTER(u32), ctypes.c_int,
                    u32, ctypes.c_int, u32]
    api.restype = u32
    buffers = {}

    def read(pid):
        found = {}
        for family, row_type in ((socket.AF_INET, Row4), (socket.AF_INET6, Row6)):
            class Table(ctypes.Structure):
                _fields_ = [('count', u32), ('rows', row_type * 1)]

            buffer = buffers.get(family)
            if buffer is None:
                buffer = ctypes.create_string_buffer(65536)
                buffers[family] = buffer
            for attempt in range(2):
                size = u32(len(buffer))
                code = api(buffer, ctypes.byref(size), False, family, 8, 0)
                if code == 122 and attempt == 0:
                    if size.value > 64 * 1024 * 1024:
                        raise ValueError('TCP table exceeds observation memory bound')
                    buffer = ctypes.create_string_buffer(size.value)
                    buffers[family] = buffer
                    continue
                if code:
                    error = OSError('TCP owner table unavailable')
                    error.winerror = int(code)
                    raise error
                break
            count = u32.from_buffer(buffer).value
            offset, width = Table.rows.offset, ctypes.sizeof(row_type)
            if offset + count * width > size.value:
                raise ValueError('Invalid TCP owner table size')
            for index in range(count):
                row = row_type.from_buffer(buffer, offset + index * width)
                if row.pid != pid or socket.ntohs(row.remote_port & 65535) != 443:
                    continue
                remote = (int(row.remote).to_bytes(4, 'little') if family == socket.AF_INET
                          else bytes(row.remote))
                address = ipaddress.ip_address(remote)
                if address.is_loopback or address.is_unspecified or address.is_link_local:
                    continue
                local = (int(row.local).to_bytes(4, 'little') if family == socket.AF_INET
                         else bytes(row.local))
                # Addresses and ports stay in memory and must never enter output.
                endpoint = (family, remote, getattr(row, 'remote_scope', 0))
                key = (endpoint, local, getattr(row, 'local_scope', 0),
                       row.local_port, int(row.created))
                created = row.created / 10000000 - 11644473600 if row.created > 0 else None
                if created is not None and not 0 < created <= time.time() + 1:
                    created = None
                found[key] = {'endpoint': endpoint, 'state': STATES.get(row.state, 'unknown'),
                              'created_epoch': created, 'family': 4 if family == socket.AF_INET else 6}
        return found

    return read


def observe(emit):
    """Observe one explicit process identity indefinitely or for N sample attempts."""
    import psutil

    process = None

    def verify():
        try:
            if not process.is_running() or abs(process.create_time() - created) > 0.01:
                raise IdentityEnded('process_identity_changed')
        except psutil.NoSuchProcess:
            raise IdentityEnded('process_exited') from None

    def read_without_creation(pid):
        found = {}
        for connection in process.net_connections(kind='tcp'):
            if not connection.raddr or connection.raddr.port != 443:
                continue
            remote = ipaddress.ip_address(connection.raddr.ip)
            if remote.is_loopback or remote.is_unspecified or remote.is_link_local:
                continue
            endpoint = (connection.family, remote.packed, 0)
            key = (endpoint, ipaddress.ip_address(connection.laddr.ip).packed,
                   0, connection.laddr.port, 0)
            found[key] = {'endpoint': endpoint, 'state': connection.status.lower(),
                          'created_epoch': None,
                          'family': 4 if connection.family == socket.AF_INET else 6}
        return found

    active, sequence, attempts, errors, missed = {}, 0, 0, 0, 0
    last_success = last_tick = recent_replacement = None
    reason = 'failed'
    try:
        pid = int(os.environ['ATM_MULTI_PID'])
        created = float(os.environ['ATM_MULTI_CREATED'])
        limit_text = os.environ.get('ATM_MULTI_TCP_SAMPLES')
        limit = None if limit_text is None else int(limit_text)
        if (os.name != 'nt' or pid <= 0 or not math.isfinite(created) or created <= 0
                or (limit is not None and limit <= 0)):
            raise ValueError('Windows, explicit process identity and positive sample limit required')
        process = psutil.Process(pid)
        verify()
        read = tcp_reader()
        source = 'Windows TCP OWNER_MODULE liCreateTimestamp (UTC FILETIME)'
        emit('tcp_start', epoch=time.time(), pid=pid, process_created_epoch=created,
             interval_seconds=INTERVAL, sample_limit=limit,
             creation_source=source,
             limitation='IPv4/IPv6 tables are sequential snapshots. Initial sightings are not '
                        'connection creation. Connections entirely between samples and same-tuple '
                        'reuse without a valid creation time may be missed. Removal means absent '
                        'from a complete snapshot, not a proven close time or cause. Replacement '
                        'candidates share a remote endpoint; causality/protocol/stream are unknown. '
                        'No socket traffic, DB access, process injection or endpoint output.')
        while limit is None or attempts < limit:
            epoch, tick, cpu = time.time(), time.monotonic(), time.process_time()
            gap = None if last_tick is None else tick - last_tick
            last_tick = tick
            missed_now = 0 if gap is None else max(0, int(gap // INTERVAL) - 1)
            missed += missed_now
            attempts += 1
            try:
                verify()
                try:
                    found = read(pid)
                except OSError as error:
                    if last_success is not None or getattr(error, 'winerror', None) not in (5, 50, 87):
                        raise
                    # Only switch before the first successful snapshot: changing the
                    # identity key later would manufacture false replacements.
                    read = read_without_creation
                    source = 'psutil Process.net_connections; creation times unavailable'
                    emit('tcp_creation_unavailable', epoch=time.time(),
                         winerror=getattr(error, 'winerror', None), creation_source=source,
                         reason='Permission or OS limitation; first observation is not creation time')
                    found = read(pid)
                verify()
            except IdentityEnded:
                raise
            except Exception as error:
                errors += 1
                emit('tcp_sample_error', epoch=epoch, ended_epoch=time.time(), attempt=attempts,
                     error_type=type(error).__name__, winerror=getattr(error, 'winerror', None),
                     complete=False, errors=errors, missed_intervals=missed,
                     creation_source=source,
                     sample_gap_seconds=None if gap is None else round(gap, 3),
                     known_connections=len(active), last_success_epoch=last_success,
                     recent_replacement_observed_epoch=recent_replacement,
                     duration_ms=round((time.monotonic()-tick)*1000, 3),
                     observer_cpu_ms=round((time.process_time()-cpu)*1000, 3),
                     reason='No connection transitions inferred from incomplete observation')
            else:
                removed = {key: item for key, item in active.items() if key not in found}
                additions, changes = [], []
                for key, item in found.items():
                    if key in active:
                        previous = active[key]
                        item.update(id=previous['id'], first_observed_epoch=previous['first_observed_epoch'])
                        if item['state'] != previous['state']:
                            changes.append(dict(id=item['id'], previous_state=previous['state'], state=item['state']))
                    else:
                        sequence += 1
                        item.update(id=sequence, first_observed_epoch=epoch)
                        candidates = [old['id'] for old in removed.values()
                                      if old['endpoint'] == item['endpoint']]
                        if candidates:
                            recent_replacement = epoch
                        additions.append(dict(id=sequence, family=item['family'], state=item['state'],
                                              created_epoch=item['created_epoch'], first_observed_epoch=epoch,
                                              creation_time_complete=item['created_epoch'] is not None,
                                              replacement_candidate_ids=candidates))
                emit('tcp_sample', epoch=epoch, ended_epoch=time.time(), attempt=attempts,
                     complete=True, connection_count=len(found),
                     creation_source=source,
                     established_count=sum(item['state'] == 'established' for item in found.values()),
                     creation_time_missing_count=sum(item['created_epoch'] is None for item in found.values()),
                     active_ids=sorted(item['id'] for item in found.values()), additions=additions,
                     removals=[dict(id=item['id'], last_observed_epoch=last_success,
                                    absence_observed_epoch=epoch, previous_state=item['state'])
                               for item in removed.values()], state_changes=changes,
                     previous_success_epoch=last_success, errors=errors, missed_intervals=missed,
                     sample_gap_seconds=None if gap is None else round(gap, 3),
                     recent_replacement_observed_epoch=recent_replacement,
                     duration_ms=round((time.monotonic()-tick)*1000, 3),
                     observer_cpu_ms=round((time.process_time()-cpu)*1000, 3))
                active, last_success = found, epoch
            if limit is not None and attempts >= limit:
                break
            # No catch-up bursts after a slow table read or scheduling delay.
            time.sleep(max(0, INTERVAL - (time.monotonic() - tick)))
        reason = 'sample_limit'
    except IdentityEnded as stop:
        reason = str(stop)
    except KeyboardInterrupt:
        reason = 'interrupted'
    except Exception as error:
        emit('tcp_error', epoch=time.time(), error_type=type(error).__name__,
             reason='Observer setup failed; sensitive exception text omitted')
        raise RuntimeError('TCP observer setup failed; see sanitized JSONL') from None
    finally:
        emit('tcp_stop', epoch=time.time(), reason=reason, attempts=attempts,
             errors=errors, missed_intervals=missed, known_connections=len(active),
             recent_replacement_observed_epoch=recent_replacement)
