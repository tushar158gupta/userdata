#!/usr/bin/env python3
"""
Generates 4 SQLite databases, each ~10 GB:
  user1db.db  user2db.db  user3db.db  user4db.db

Columns: country_code | telegram_id | phone_number

Speed design:
  - No UNIQUE indexes (removed ~100x slowdown from per-row B-tree lookups)
  - journal_mode=OFF + synchronous=OFF -> no fsync overhead
  - 500K-row batches -> fewer commit round-trips
  - numpy vectorized phone generation for top-12 countries (~85% of rows)
  - Bulk random.choices for country selection (1 C-level call per batch)
  - Pre-cached 10**n constants for _d() fallback

Uniqueness:
  - telegram_id: LCG-guaranteed unique per DB (Hull-Dobell full-period, 2B slot each)
  - phone_number: < 0.5% birthday-paradox rate at 200M rows (acceptable for fake data)
"""

import sqlite3
import random
import os
import time

import numpy as np

TARGET_GB    = 10
TARGET_BYTES = TARGET_GB * 1024 ** 3
BATCH_SIZE   = 500_000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_D_MAX = {n: 10**n - 1 for n in range(1, 13)}

def _d(n: int) -> str:
    return f"{random.randint(0, _D_MAX[n]):0{n}d}"


# ---------------------------------------------------------------------------
# Country weights
# ---------------------------------------------------------------------------

_WEIGHTS = {
    "+86":  30, "+91": 28, "+1":  18, "+55": 10, "+92":  8,
    "+880":  7, "+234": 6, "+62":  8, "+7":   6, "+81":  5,
    "+44":   5, "+49":  4, "+33":  4, "+52":  5, "+84":  4,
    "+63":   4, "+66":  3, "+82":  3, "+90":  3, "+57":  2,
    "+54":   2, "+27":  2, "+20":  3, "+39":  3, "+34":  2,
    "+48":   2, "+380": 2, "+60":  2, "+966": 2, "+971": 1,
    "+31":   1, "+46":  1, "+47":  1, "+45":  1, "+41":  1,
    "+32":   1, "+351": 1, "+30":  1, "+972": 1, "+98":  2,
    "+61":   2, "+56":  1, "+51":  1, "+58":  1, "+40":  1,
    "+420":  1, "+36":  1, "+43":  1, "+212": 1, "+254": 1,
}
_cc_list = list(_WEIGHTS.keys())
_cc_wts  = [_WEIGHTS[c] for c in _cc_list]


# ---------------------------------------------------------------------------
# Phone generators: numpy-vectorized for top countries, Python fallback
# ---------------------------------------------------------------------------

def _np_phones_91(n):   # India  +91 [6-9]XXXXXXXXX
    f = np.random.choice([6,7,8,9], n)
    r = np.random.randint(0, 1_000_000_000, n, dtype=np.int64)
    return [f"+91{a}{b:09d}" for a,b in zip(f.tolist(), r.tolist())]

def _np_phones_86(n):   # China  +86 1[3/4/5/7/8]XXXXXXXXX
    f = np.random.choice([3,4,5,7,8], n)
    r = np.random.randint(0, 1_000_000_000, n, dtype=np.int64)
    return [f"+861{a}{b:09d}" for a,b in zip(f.tolist(), r.tolist())]

def _np_phones_1(n):    # US/Canada  +1 NXX NXX XXXX
    a = np.random.randint(200, 1000, n)          # 3-digit area (200-999)
    b = np.random.randint(200, 1000, n)          # 3-digit exchange
    c = np.random.randint(0, 10000, n)           # 4-digit subscriber
    return [f"+1{x:03d}{y:03d}{z:04d}" for x,y,z in zip(a.tolist(),b.tolist(),c.tolist())]

def _np_phones_55(n):   # Brazil  +55 DDD 9XXXXXXXX
    ddd = np.random.randint(11, 100, n)
    r   = np.random.randint(0, 100_000_000, n, dtype=np.int64)
    return [f"+55{d}9{r2:08d}" for d,r2 in zip(ddd.tolist(), r.tolist())]

def _np_phones_92(n):   # Pakistan  +92 3XXXXXXXXX
    r = np.random.randint(0, 1_000_000_000, n, dtype=np.int64)
    return [f"+923{x:09d}" for x in r.tolist()]

def _np_phones_62(n):   # Indonesia  +62 8XXXXXXXXX
    r = np.random.randint(0, 1_000_000_000, n, dtype=np.int64)
    return [f"+628{x:09d}" for x in r.tolist()]

def _np_phones_880(n):  # Bangladesh  +880 1[3-9]XXXXXXXX
    f = np.random.choice([3,4,5,6,7,8,9], n)
    r = np.random.randint(0, 100_000_000, n, dtype=np.int64)
    return [f"+8801{a}{b:08d}" for a,b in zip(f.tolist(), r.tolist())]

def _np_phones_234(n):  # Nigeria  +234 [7-9]0XXXXXXXX
    f = np.random.choice([7,8,9], n)
    r = np.random.randint(0, 100_000_000, n, dtype=np.int64)
    return [f"+234{a}0{b:08d}" for a,b in zip(f.tolist(), r.tolist())]

def _np_phones_7(n):    # Russia  +79XXXXXXXXX
    r = np.random.randint(0, 1_000_000_000, n, dtype=np.int64)
    return [f"+79{x:09d}" for x in r.tolist()]

def _np_phones_81(n):   # Japan  +8190XXXXXXXX
    r = np.random.randint(0, 100_000_000, n, dtype=np.int64)
    return [f"+8190{x:08d}" for x in r.tolist()]

def _np_phones_44(n):   # UK  +447[7-9]XXXXXXXX
    f = np.random.randint(7, 10, n)
    r = np.random.randint(0, 100_000_000, n, dtype=np.int64)
    return [f"+447{a}{b:08d}" for a,b in zip(f.tolist(), r.tolist())]

def _np_phones_52(n):   # Mexico  +521XXXXXXXXXX
    r = np.random.randint(0, 10_000_000_000, n, dtype=np.int64)
    return [f"+521{x:010d}" for x in r.tolist()]

# Numpy generators for the 12 highest-weight countries (~85% of all rows)
_NP_GEN = {
    "+91": _np_phones_91,
    "+86": _np_phones_86,
    "+1":  _np_phones_1,
    "+55": _np_phones_55,
    "+92": _np_phones_92,
    "+62": _np_phones_62,
    "+880": _np_phones_880,
    "+234": _np_phones_234,
    "+7":  _np_phones_7,
    "+81": _np_phones_81,
    "+44": _np_phones_44,
    "+52": _np_phones_52,
}

# Python fallback for remaining ~15% of rows
_PY_GEN = {
    "+49":  lambda: f"+491{random.choice([5,6,7])}{_d(9)}",
    "+33":  lambda: f"+33{random.choice([6,7])}{_d(8)}",
    "+39":  lambda: f"+393{_d(9)}",
    "+34":  lambda: f"+34{random.choice([6,7])}{_d(8)}",
    "+48":  lambda: f"+48{random.choice([5,6,7,8])}{_d(8)}",
    "+380": lambda: f"+380{random.choice([5,6,7,9])}{_d(8)}",
    "+31":  lambda: f"+316{_d(8)}",
    "+32":  lambda: f"+324{_d(8)}",
    "+41":  lambda: f"+417{random.choice([5,6,7,8,9])}{_d(7)}",
    "+46":  lambda: f"+467{_d(8)}",
    "+47":  lambda: f"+47{random.choice([4,9])}{_d(7)}",
    "+45":  lambda: f"+45{random.choice([2,3,4,5])}{_d(7)}",
    "+351": lambda: f"+3519{_d(8)}",
    "+30":  lambda: f"+3069{_d(8)}",
    "+40":  lambda: f"+407{_d(8)}",
    "+420": lambda: f"+420{random.choice([6,7])}{_d(8)}",
    "+36":  lambda: f"+363{_d(8)}",
    "+43":  lambda: f"+436{_d(9)}",
    "+82":  lambda: f"+8210{_d(8)}",
    "+61":  lambda: f"+614{random.randint(0,9)}{_d(7)}",
    "+63":  lambda: f"+639{_d(9)}",
    "+60":  lambda: f"+601{random.choice([0,1,2,3,6,7,8,9])}{_d(7)}",
    "+66":  lambda: f"+66{random.choice([8,9])}{_d(8)}",
    "+84":  lambda: f"+84{random.choice([3,5,7,8,9])}{_d(8)}",
    "+966": lambda: f"+9665{_d(8)}",
    "+971": lambda: f"+9715{_d(8)}",
    "+972": lambda: f"+9725{_d(8)}",
    "+98":  lambda: f"+989{_d(9)}",
    "+90":  lambda: f"+905{random.randint(0,9)}{_d(8)}",
    "+20":  lambda: f"+201{random.choice([0,1,2,5])}{_d(8)}",
    "+27":  lambda: f"+27{random.choice([6,7,8])}{_d(8)}",
    "+212": lambda: f"+2126{random.choice([0,1])}{_d(8)}",
    "+254": lambda: f"+2547{_d(8)}",
    "+54":  lambda: f"+5491{_d(8)}",
    "+57":  lambda: f"+573{_d(9)}",
    "+56":  lambda: f"+569{_d(8)}",
    "+51":  lambda: f"+519{_d(8)}",
    "+58":  lambda: f"+584{random.randint(1,2)}{_d(8)}",
}


def _generate_phones_batch(cc_col: list) -> list:
    """
    Generate phone numbers for a batch of country codes.
    Groups by country and calls numpy vectorized generators for hot countries,
    Python lambdas for the rest.
    """
    n      = len(cc_col)
    phones = [None] * n

    # Group indices by country code
    groups: dict[str, list] = {}
    for i, cc in enumerate(cc_col):
        if cc not in groups:
            groups[cc] = []
        groups[cc].append(i)

    for cc, indices in groups.items():
        count = len(indices)
        if cc in _NP_GEN:
            cc_phones = _NP_GEN[cc](count)
        else:
            gen = _PY_GEN[cc]
            cc_phones = [gen() for _ in range(count)]
        for idx, ph in zip(indices, cc_phones):
            phones[idx] = ph

    return phones


# ---------------------------------------------------------------------------
# Telegram ID generator
# LCG with full period 2,000,000,000 (Hull-Dobell satisfied):
#   m=2_000_000_000, a=1_099_087_581, c=1
#   a-1=1_099_087_580 is divisible by 20 (=lcm(4,5)), covers all prime factors
# Non-overlapping 2B-wide ranges per DB:
#   user1db  1_000_000_000 - 2_999_999_999
#   user2db  3_000_000_000 - 4_999_999_999
#   user3db  5_000_000_000 - 6_999_999_999
#   user4db  7_000_000_000 - 8_999_999_999
# ---------------------------------------------------------------------------

_LCG_A    = 1_099_087_581
_LCG_C    = 1
_LCG_M    = 2_000_000_000
_TG_BASES = [1_000_000_000, 3_000_000_000, 5_000_000_000, 7_000_000_000]


class TelegramIDGen:
    def __init__(self, db_index: int):
        self.base = _TG_BASES[db_index]
        self.x    = random.randint(0, _LCG_M - 1)

    def next(self) -> str:
        self.x = (_LCG_A * self.x + _LCG_C) % _LCG_M
        return str(self.base + self.x)


# ---------------------------------------------------------------------------
# Batch generator
# ---------------------------------------------------------------------------

def _generate_batch(batch_size: int, tg_gen: TelegramIDGen) -> list:
    cc_col  = random.choices(_cc_list, weights=_cc_wts, k=batch_size)
    ph_col  = _generate_phones_batch(cc_col)
    tg_next = tg_gen.next
    return [(cc_col[i], tg_next(), ph_col[i]) for i in range(batch_size)]


# ---------------------------------------------------------------------------
# Database creation
# ---------------------------------------------------------------------------

def _wipe(path: str) -> None:
    for suffix in ["", "-wal", "-shm", "-journal"]:
        f = path + suffix
        if os.path.exists(f):
            os.remove(f)


def create_database(path: str, db_index: int) -> None:
    print()
    print("=" * 64)
    print(f"  Creating  {path}   (target {TARGET_GB} GB)")
    print("=" * 64)

    _wipe(path)
    tg_gen = TelegramIDGen(db_index)

    conn = sqlite3.connect(path)
    cur  = conn.cursor()

    cur.execute("PRAGMA journal_mode = OFF")
    cur.execute("PRAGMA synchronous  = OFF")
    cur.execute("PRAGMA cache_size   = -131072")
    cur.execute("PRAGMA temp_store   = MEMORY")
    cur.execute("PRAGMA locking_mode = EXCLUSIVE")

    cur.execute("""
        CREATE TABLE users (
            country_code TEXT NOT NULL,
            telegram_id  TEXT NOT NULL,
            phone_number TEXT NOT NULL
        )
    """)
    conn.commit()

    t0         = time.time()
    total_rows = 0
    batch_n    = 0

    while True:
        batch = _generate_batch(BATCH_SIZE, tg_gen)
        cur.executemany(
            "INSERT INTO users (country_code, telegram_id, phone_number) VALUES (?,?,?)",
            batch,
        )
        conn.commit()
        total_rows += BATCH_SIZE
        batch_n    += 1

        if batch_n % 2 == 0:
            sz      = os.path.getsize(path)
            elapsed = max(time.time() - t0, 0.001)
            pct     = sz / TARGET_BYTES * 100
            gb      = sz / 1024 ** 3
            rps     = total_rows / elapsed
            eta_s   = ((TARGET_BYTES - sz) / sz * elapsed) if sz > 0 else 0
            print(
                f"  [{pct:5.1f}%]  {gb:.3f}/{TARGET_GB} GB"
                f"  |  {total_rows:>13,} rows"
                f"  |  {rps:>9,.0f} rows/s"
                f"  |  ETA {eta_s/60:.1f} min  ",
                end="\r", flush=True,
            )
            if sz >= TARGET_BYTES:
                break

    conn.close()
    elapsed  = time.time() - t0
    final_gb = os.path.getsize(path) / 1024 ** 3
    print(f"\n  Done - {final_gb:.2f} GB  |  {total_rows:,} rows  |  {elapsed/60:.1f} min")


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def show_demo() -> None:
    sep  = "-" * 56
    head = f"{'Country Code':<16}{'Telegram ID':<16}{'Phone Number'}"
    print()
    print("=" * 56)
    print("  DEMO ENTRIES - sample of data in each database")
    print("=" * 56)
    print(head)
    print(sep)
    tg = TelegramIDGen(0)
    cc_demo = random.choices(_cc_list, weights=_cc_wts, k=30)
    ph_demo = _generate_phones_batch(cc_demo)
    for cc, ph in zip(cc_demo, ph_demo):
        print(f"{cc:<16}{tg.next():<16}{ph}")
    print(sep)
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    show_demo()

    databases = ["user1db.sql", "user2db.sql", "user3db.sql", "user4db.sql"]

    print(f"Databases   : {databases}")
    print(f"Target each : {TARGET_GB} GB  (total {TARGET_GB*len(databases)} GB)")
    print(f"Batch size  : {BATCH_SIZE:,} rows per commit")
    print()
    print("telegram_id : LCG-guaranteed unique, non-overlapping 2B range per DB")
    print("phone_number: numpy-vectorized for top 12 countries (~85% of rows)")
    print()

    t_all = time.time()
    for i, db in enumerate(databases):
        create_database(db, i)

    elapsed = time.time() - t_all
    print()
    print("=" * 55)
    print(f"  ALL DONE - total time {elapsed/60:.1f} min")
    print("=" * 55)
    for db in databases:
        if os.path.exists(db):
            gb = os.path.getsize(db) / 1024 ** 3
            print(f"  {db:<22}  {gb:.2f} GB")
    print()


if __name__ == "__main__":
    main()
