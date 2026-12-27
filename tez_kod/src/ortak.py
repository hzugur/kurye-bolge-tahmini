"""tez_kod pipeline'ının ortak yardımcıları: yollar, --limit, akışlı JSON okuma, pilot zone mantığı."""
import argparse
import re
import sys
from pathlib import Path

import ijson

TEZ_KOD = Path(__file__).resolve().parents[1]
ROOT = TEZ_KOD.parent
sys.path.insert(0, str(ROOT))
from config import DATA_DIR, TRAIN_INPUTS, SEED  # noqa: E402,F401  (veri yolu tek yerde)

START = '__STATION__'  # pilot_inceleme.py ile aynı istasyon belirteci


def parse_args(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument('--limit', type=int, default=None,
                   help='route_data.json dosya sırasındaki ilk N rota (varsayılan: hepsi)')
    return p.parse_args()


def out_dir(limit):
    """Tam veri: tez_kod/outputs/. --limit N: tez_kod/outputs/limit_N/ (tam veri çıktılarını ezmez)."""
    d = TEZ_KOD / 'outputs' / ('' if limit is None else f'limit_{limit}')
    d.mkdir(parents=True, exist_ok=True)
    return d


class _NanToNull:
    """Ham JSON'daki değer konumlu `NaN` belirtecini (geçersiz JSON) `null`'a çevirerek akışla okur.
    ijson NaN desteklemez. Parçalar son ',' / '{' / '[' karakterinden bölünür; `: NaN` kalıbı bu
    karakterleri içermediği için parça sınırında bölünemez. Değiştirilen sayısı `replaced`'te tutulur."""
    PAT = re.compile(rb'(:\s*)NaN')

    def __init__(self, f, chunk=1 << 20):
        self.f, self.chunk, self.tail, self.out, self.eof = f, chunk, b'', b'', False
        self.replaced = 0
        self.raw_nan = 0  # ham metinde geçen tüm 'NaN' sayısı (doğrulama için)

    def _fill(self):
        data = self.f.read(self.chunk)
        if not data:
            self.eof = True
            emit, self.tail = self.tail, b''
        else:
            data = self.tail + data
            cut = max(data.rfind(b','), data.rfind(b'{'), data.rfind(b'[')) + 1
            if cut == 0:
                self.tail = data
                return
            emit, self.tail = data[:cut], data[cut:]
        self.raw_nan += emit.count(b'NaN')
        emit, n = self.PAT.subn(rb'\1null', emit)
        self.replaced += n
        self.out += emit

    def read(self, n=-1):
        if n == 0:
            return b''
        while not self.eof and (n < 0 or len(self.out) < n):
            self._fill()
        if n < 0:
            r, self.out = self.out, b''
        else:
            r, self.out = self.out[:n], self.out[n:]
        return r


def stream(path, stats=None):
    """Üst düzey {route_id: nesne} JSON'unu ijson ile rota rota akıtır (dosyayı belleğe yüklemez).
    stats dict verilirse okuma sonunda NaN sayaçları yazılır."""
    with open(path, 'rb') as f:
        w = _NanToNull(f)
        for rid, obj in ijson.kvitems(w, '', use_float=True):
            yield rid, obj
        if stats is not None:
            stats.update(raw_nan=w.raw_nan, nan_to_null=w.replaced, complete=w.eof)


def zone(s):
    """pilot_inceleme.py'deki zone() ile birebir: geçerli zone yalnız boş olmayan string.
    (NaN, akış filtresinde None'a dönüşür; ikisi de 'eksik' sayılır.)"""
    v = s.get('zone_id')
    return v if isinstance(v, str) and v.strip() else None


def blocks(route, actual):
    """pilot_inceleme.py blocks() — mantık birebir kopya (yeniden icat edilmedi).
    route={'stops': {sid: {'type', 'zone_id'}}}, actual={'actual': {sid: sıra}}.
    - Ardışık aynı Known zone tek blok; geri dönüşler ayrı blok olarak korunur.
    - Her eksik zone'lu Dropoff kendi 'Missing' bloğudur; iki yanındaki aynı zone birleştirilmez.
    - İlk blok istasyon olmalı, rotada tek istasyon bloğu olmalı."""
    seq = actual['actual']; assert set(seq) == set(route['stops'])
    assert sorted(seq.values()) == list(range(len(seq)))
    result = []; stoprows = []
    for sid in sorted(seq, key=seq.get):
        s = route['stops'][sid]; isstation = s['type'] == 'Station'; z = zone(s)
        token = START if isstation else z if z is not None else '__MISSING__:' + sid
        kind = 'Station' if isstation else 'Known' if z else 'Missing'
        stoprows.append(dict(stop_id=sid, actual_order=seq[sid], type=s['type'], zone_id=z or '',
                             zone_missing=int(not isstation and z is None)))
        if kind == 'Known' and result and result[-1]['kind'] == 'Known' and result[-1]['token'] == token:
            result[-1]['stop_ids'].append(sid); result[-1]['last_order'] = seq[sid]
        else:
            result.append(dict(token=token, kind=kind, stop_ids=[sid], first_order=seq[sid], last_order=seq[sid]))
    assert result[0]['kind'] == 'Station' and sum(b['kind'] == 'Station' for b in result) == 1
    return result, stoprows


def blocks_selftest():
    """pilot_inceleme.py tests() içindeki blok testleri (kenar testleri 03'e ait, burada yok)."""
    def dummy(tokens):
        ss = {'ST': {'type': 'Station', 'zone_id': None}}
        ss.update({f'S{i}': {'type': 'Dropoff', 'zone_id': t} for i, t in enumerate(tokens)})
        return {'stops': ss}, {'actual': {s: i for i, s in enumerate(ss)}}
    r, q = dummy(['A', 'A', 'B', 'B', 'A', 'C']); b, _ = blocks(r, q)
    assert [x['token'] for x in b] == [START, 'A', 'B', 'A', 'C']
    r, q = dummy(['A', None, 'B']); b, _ = blocks(r, q)
    assert len(b) == 4
    r, q = dummy(['A', None, 'A']); b, _ = blocks(r, q)
    assert len(b) == 4
    return 3


def memory_mb():
    """(şu anki, tepe) süreç belleği MB. Windows: GetProcessMemoryInfo; Unix: resource (yalnız tepe)."""
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                        ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                        ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL('kernel32'); psapi = ctypes.WinDLL('psapi')
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.WorkingSetSize / 2**20, c.PeakWorkingSetSize / 2**20
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return float('nan'), peak


def first_route_ids(limit):
    """route_data.json dosya sırasındaki ilk N route_id (limit=None → None, filtre yok)."""
    if limit is None:
        return None
    ids = []
    for rid, _ in stream(TRAIN_INPUTS / 'route_data.json'):
        ids.append(rid)
        if len(ids) == limit:
            break
    return ids
