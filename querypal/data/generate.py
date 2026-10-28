"""Synthetic EduTest data (spec section 4). `generate(scale, seed, out_dir)` writes one CSV per table.

Same seed, same bytes. Dates are day offsets from START inside this file (negative = before the window).
Test scores come from a 2PL IRT model: p(correct) = sigmoid(a_item * (theta_user - b_item)).
"""
import calendar
import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from faker import Faker

ENGINE_TABLES = {
    "mysql": ["organizations", "users", "classes", "tests", "questions", "test_questions",
              "test_assignments", "attempts", "responses"],
    "postgres": ["plans", "contracts", "invoices", "payments", "support_tickets", "crm_accounts",
                 "content_licenses"],
    "redshift": ["dim_date", "fact_attempt", "fact_response", "daily_org_usage", "proctoring_events",
                 "candidate_funnel"],
}

START, END = date(2024, 10, 29), date(2026, 10, 28)  # 24 months ending on the "today" of the demo
ND = (END - START).days + 1  # 730 days, day index ND-1 is today
LAST = ND - 2  # last day the nightly warehouse load has (2026-10-27)
NOW = (ND - 1) * 86400 + 12 * 3600  # "now" in seconds from START midnight: 2026-10-28 12:00
T0 = np.datetime64(START)

TYPES = ["school", "university", "employer"]
REGIONS = ["NA", "EMEA", "APAC", "LATAM"]
COUNTRIES = [["US", "CA"], ["GB", "DE", "AE", "ZA"], ["IN", "AU", "SG"], ["BR", "MX"]]
SUBJ = [("Mathematics", 0), ("Science", 0), ("English", 0), ("Social Studies", 0),
        ("Calculus", 1), ("Physics", 1), ("Programming", 1), ("Statistics", 1), ("Economics", 1),
        ("Logical Reasoning", 2), ("Numerical Reasoning", 2), ("Verbal Reasoning", 2), ("Coding", 2),
        ("Situational Judgement", 2)]
KINDS = [["Unit Test", "Midterm", "Final Exam", "Practice Set", "Quiz"]] * 2 + [
    ["Screening Assessment", "Skills Test", "Pre-Interview Screen"]]
PLANS = [(1, "School Basic", "school", 1.5), (2, "School Plus", "school", 2.4), (3, "Campus", "university", 3.2),
         (4, "University Enterprise", "university", 4.5), (5, "Hiring Starter", "employer", 12.0),
         (6, "Hiring Growth", "employer", 18.0), (7, "Hiring Enterprise", "employer", 25.0)]
PLAN_BY_TYPE = [[1, 2], [3, 4], [5, 6, 7]]
STAGES = ["invited", "started", "completed", "shortlisted", "interviewed", "offered", "hired"]
EVENTS = {"tab_switch": "low", "copy_paste": "medium", "face_not_visible": "medium",
          "multiple_faces": "high", "phone_detected": "high"}
INDUSTRIES = ["Technology", "Healthcare", "Finance", "Retail", "Manufacturing", "Consulting"]

# Per org type (school, university, employer). Month index 1..12, index 0 is padding.
ORGS_AT_1 = [150, 80, 70]
USER_SHARE = [0.55, 0.30, 0.15]
STAFF_P = [0.06, 0.04, 0.03]
STAFF_ROLE = ["teacher", "teacher", "admin"]
TAKER_ROLE = ["student", "student", "candidate"]
ASSIGN_LAMBDA = [3.6, 3.6, 2.6]
THETA_MU = [0.0, 0.3, 0.2]
PROCTOR_P = [0.05, 0.35, 0.8]
RETAKE_P = [0.3, 0.3, 0.05]
SEAT_FACTOR = [1.0, 1.0, 0.25]
SEASON = [  # school peaks Mar and Nov, university peaks Oct and Dec and May, hiring peaks Jan and Sep
    [0, .9, 1.1, 2.0, .9, 1.2, .3, .15, .4, 1.0, 1.2, 2.0, .8],
    [0, .9, 1.0, 1.3, .8, 1.8, .8, .3, .5, 1.0, 1.6, 1.4, 1.8],
    [0, 2.5, 1.2, 1.0, 1.0, 1.0, .6, .9, .9, 2.5, 1.1, 1.0, .6],
]

_DAYS = [START + timedelta(i) for i in range(ND)]
_WEEKDAY = np.array([1, 1, 1, 1, 1, .35, .25])[[d.weekday() for d in _DAYS]]
_MONTH = np.array([d.month for d in _DAYS])
_W = [np.array(s)[_MONTH] * _WEEKDAY for s in SEASON]
_CDF = [np.cumsum(w) / w.sum() for w in _W]
_FIRSTS = [i for i, d in enumerate(_DAYS) if d.day == 1]


def pick_days(rng, tcode, lo, hi):
    """Draw a day index in [lo, hi] per row, with the seasonality of that row's org type."""
    out = np.empty(len(lo), dtype=np.int64)
    for k in range(3):
        m = tcode == k
        c = _CDF[k]
        c0 = np.concatenate(([0.0], c[:-1]))[lo[m]]
        u = c0 + rng.random(m.sum()) * (c[hi[m]] - c0)
        out[m] = np.clip(np.searchsorted(c, u, side="right"), lo[m], hi[m])
    return out


def dstr(day):
    return (T0 + np.asarray(day).astype("timedelta64[D]")).astype(str)


def dkey(day):
    return np.char.replace(dstr(day), "-", "").astype(np.int64)


def tstr(sec):
    t = T0.astype("datetime64[s]") + np.asarray(sec).astype("timedelta64[s]")
    return np.char.replace(t.astype(str), "T", " ")


def nul(a, mask):
    a = np.asarray(a).astype(object)
    a[mask] = None
    return a


def write(out: Path, name, cols, *data):
    data = [np.asarray(c) for c in data]
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        lists = [[r"\N" if v is None else v for v in c.tolist()] if c.dtype == object else c.tolist() for c in data]
        w.writerows(zip(*lists))
    return len(data[0])


def generate(scale: float, seed: int, out_dir: Path) -> dict[str, int]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    fake = Faker()
    fake.seed_instance(seed)
    counts: dict[str, int] = {}

    def W(name, cols, *data):
        counts[name] = write(out, name, cols, *data)

    def rows(name, cols, rs):  # rs: list of tuples
        W(name, cols, *[list(c) for c in zip(*rs)])

    def at_time(day, lo_h=8, hi_h=21):  # seconds from START midnight; "today" only has the morning
        last = day == ND - 1
        n = len(day)
        sec = np.where(last, rng.integers(7 * 3600, 12 * 3600, n), rng.integers(lo_h * 3600, hi_h * 3600, n))
        return day * 86400 + sec

    # ---- organizations ------------------------------------------------------------------------------------
    n_t = [max(1, round(c * scale)) for c in ORGS_AT_1]
    N = sum(n_t)
    otype = rng.permutation(np.repeat([0, 1, 2], n_t))
    region_i = rng.choice(4, N, p=[.4, .3, .2, .1])
    country = [COUNTRIES[r][rng.integers(len(COUNTRIES[r]))] for r in region_i]
    created = np.where(rng.random(N) < .5, -rng.integers(30, 700, N), rng.integers(0, 600, N))
    churn = rng.integers(150, 700, N)
    churned = (rng.random(N) < .12) & (churn > np.maximum(created, 0) + 90)
    # ponytail: the first org of each type is old and never churns, so tiny scales still show every season
    for k in range(3):
        a = np.flatnonzero(otype == k)[0]
        created[a], churned[a] = -400, False
    start_i = np.maximum(created, 0)
    end_i = np.where(churned, churn, ND - 1)
    suffix = [["Public School", "High School", "Academy", "District School"],
              ["University", "Institute of Technology", "College", "State University"]]
    oname = [f"{fake.city()} {fake.random_element(suffix[t])}" if t < 2 else fake.company() for t in otype]
    W("organizations", ["id", "name", "type", "region", "country", "created_at", "is_active"],
      np.arange(1, N + 1), oname, np.array(TYPES)[otype], np.array(REGIONS)[region_i], country, dstr(created),
      (~churned).astype(int))

    # ---- users and classes --------------------------------------------------------------------------------
    ucount = np.zeros(N, dtype=int)
    for k in range(3):
        idx = np.flatnonzero(otype == k)
        w = rng.lognormal(0, .6, len(idx))
        ucount[idx] = 3 + rng.multinomial(round(60000 * scale * USER_SHARE[k]) - 3 * len(idx), w / w.sum())
    U = ucount.sum()
    uid = np.arange(1, U + 1)
    uorg = np.repeat(np.arange(N), ucount)  # 0-based org index per user
    ofirst = np.cumsum(ucount) - ucount
    ut = otype[uorg]
    staff = rng.random(U) < np.array(STAFF_P)[ut]
    staff[ofirst] = True
    role = np.where(staff, np.array(STAFF_ROLE)[ut], np.array(TAKER_ROLE)[ut])
    lo, hi = created[uorg], end_i[uorg] - 5
    ucreated = np.where(staff, lo, lo + (rng.beta(1, 1.8, U) * (hi - lo)).astype(int))
    theta = rng.normal(0, 1, U) + np.array(THETA_MU)[ut] + rng.normal(0, .3, N)[uorg]
    class_of = np.zeros(U, dtype=int)  # 0 = no class
    classes, staff_of = [], []
    for o in range(N):
        s, n = ofirst[o], ucount[o]
        staff_of.append(uid[s:s + n][staff[s:s + n]])
        if otype[o] == 2:
            continue
        k, first = max(1, n // 25), len(classes) + 1
        class_of[s:s + n][~staff[s:s + n]] = first + rng.integers(0, k, int((~staff[s:s + n]).sum()))
        for j in range(k):
            cc = min(created[o] + int(rng.integers(0, 30)), ND - 1)
            if otype[o] == 0:
                g = int(rng.integers(6, 13))
                classes.append((first + j, o + 1, f"Grade {g}-{'ABCD'[j % 4]}", rng.choice(staff_of[o]), g, cc))
            else:
                dept = fake.random_element(["CS", "MATH", "PHYS", "ECON", "STAT"])
                classes.append((first + j, o + 1, f"{dept} {100 * int(rng.integers(1, 5)) + j}", rng.choice(staff_of[o]), None, cc))
    names = [fake.name() for _ in range(U)]
    W("users", ["id", "organization_id", "class_id", "role", "name", "email", "created_at"],
      uid, uorg + 1, nul(class_of, class_of == 0), role, names, [f"user{i}@org{o + 1}.example.com" for i, o in zip(uid, uorg)],
      dstr(ucreated))
    rows("classes", ["id", "organization_id", "name", "teacher_id", "grade_level", "created_at"],
         [c[:5] + (str(dstr(c[5])),) for c in classes])
    write(out, "_truth_user_ability", ["user_id", "theta"], uid, np.round(theta, 3))  # test-only: the latent ability

    # ---- questions, tests, test_questions -----------------------------------------------------------------
    S = len(SUBJ)
    per = max(15, round(6000 * scale / S))
    Q = S * per
    qsub = np.repeat(np.arange(S), per)
    qb = rng.normal(-.3, 1, Q).clip(-3, 3)  # IRT difficulty (a little easier than the average taker)
    qa = np.exp(rng.normal(.1, .35, Q)).clip(.4, 2.5)  # IRT discrimination
    W("questions", ["id", "subject", "question_type", "difficulty", "discrimination", "created_at"],
      np.arange(1, Q + 1), np.array([s[0] for s in SUBJ])[qsub], rng.choice(["mcq", "numeric", "true_false"], Q, p=[.7, .2, .1]),
      np.round(qb, 3), np.round(qa, 3), dstr(-rng.integers(30, 700, Q)))

    tests, tq_q, tq_start, tq_n, tq_rows = [], [], [], [], []  # tests: (org0 or -1, subject, created, by, ...)

    def add_test(org, s, created_off, by):
        qs = s * per + rng.choice(per, int(rng.integers(8, 15)), replace=False)
        t = len(tests)
        tq_start.append(len(tq_q))
        tq_n.append(len(qs))
        tq_q.extend(qs.tolist())
        tq_rows.extend((t + 1, int(q) + 1, i + 1, 1 + int(qb[q] > 1)) for i, q in enumerate(qs))
        kind = KINDS[SUBJ[s][1]][int(rng.integers(0, len(KINDS[SUBJ[s][1]])))]
        tests.append((org, s, created_off, by, f"{SUBJ[s][0]} {kind} {t + 1}", int(rng.choice([20, 30, 45, 60])),
                      int(rng.choice([50, 55, 60, 65, 70])), org < 0, "archived" if rng.random() < .1 else "published"))
        return t

    n_lib = max(S, round(200 * scale))
    for i in range(n_lib):
        add_test(-1, i % S, -int(rng.integers(100, 700)), -1)
    lib_by_type = [[t for t in range(n_lib) if SUBJ[tests[t][1]][1] == k] for k in range(3)]
    own = [[] for _ in range(N)]
    for o in range(N):
        subs = [i for i, s in enumerate(SUBJ) if s[1] == otype[o]]
        for _ in range(2 + ucount[o] // 50):
            c = min(created[o] + int(rng.integers(0, 30)), end_i[o] - 10)
            own[o].append(add_test(o, subs[int(rng.integers(len(subs)))], c, int(rng.choice(staff_of[o]))))
    T = len(tests)
    t_org = np.array([t[0] for t in tests])
    t_created = np.array([t[2] for t in tests])
    t_by = np.array([t[3] for t in tests])
    t_pass = np.array([t[6] for t in tests])
    W("tests", ["id", "organization_id", "title", "subject", "created_by", "duration_min", "pass_mark", "is_library",
                "status", "created_at"],
      np.arange(1, T + 1), nul(t_org + 1, t_org < 0), [t[4] for t in tests], [SUBJ[t[1]][0] for t in tests],
      nul(t_by, t_by < 0), [t[5] for t in tests], t_pass, [int(t[7]) for t in tests], [t[8] for t in tests], dstr(t_created))
    rows("test_questions", ["test_id", "question_id", "position", "points"], tq_rows)
    TQ_Q, TQ_PTS = np.array(tq_q), np.array([r[3] for r in tq_rows])
    TQ_START, TQ_N = np.array(tq_start), np.array(tq_n)

    # ---- content licenses (library tests an org may use) -------------------------------------------------
    pools, lic = [], []
    for o in range(N):
        libs = lib_by_type[otype[o]]
        got = rng.choice(libs, min(len(libs), int(rng.integers(2, 6))), replace=False)
        pools.append(np.array(own[o] + got.tolist()))
        for t in got:
            ltype = str(rng.choice(["annual", "perpetual", "per_seat"], p=[.6, .2, .2]))
            # ponytail: annual and per-seat licenses auto-renew, so end_date is the end of the current period
            end = None if ltype == "perpetual" else end_i[o] if churned[o] else created[o] + 365 * ((ND - 1 - created[o]) // 365 + 1) - 1
            fee = float(rng.integers(2500, 5000) if ltype == "perpetual" else rng.integers(600, 1800))
            lic.append((len(lic) + 1, o + 1, int(t) + 1, ltype, created[o], end, fee, "expired" if churned[o] else "active"))
    rows("content_licenses", ["id", "organization_id", "test_id", "license_type", "start_date", "end_date", "fee_usd", "status"],
         [l[:4] + (str(dstr(l[4])), None if l[5] is None else str(dstr(l[5]))) + l[6:] for l in lic])

    # ---- assignments --------------------------------------------------------------------------------------
    a_u, a_t = [], []
    for o in range(N):
        s, n = ofirst[o], ucount[o]
        takers = np.flatnonzero(~staff[s:s + n]) + s
        pool = pools[o]
        k = np.minimum(rng.poisson(ASSIGN_LAMBDA[otype[o]], len(takers)), len(pool))
        pick = np.argsort(rng.random((len(takers), len(pool))), axis=1)
        a_u.append(np.repeat(takers, k))
        a_t.append(pool[pick][np.arange(len(pool))[None, :] < k[:, None]])
    au, at = np.concatenate(a_u), np.concatenate(a_t)
    ao = uorg[au]
    hi_d = end_i[ao]
    lo_d = np.minimum(np.maximum(np.maximum(ucreated[au], t_created[at]), 0), hi_d)
    aday = pick_days(rng, otype[ao], lo_d, hi_d)
    order = np.argsort(aday, kind="stable")
    au, at, ao, aday = au[order], at[order], ao[order], aday[order]
    A = len(au)
    due = aday + rng.integers(7, 22, A)

    # ---- attempts and responses (2PL IRT) -----------------------------------------------------------------
    def simulate(ai, day, no):
        n = len(ai)
        u, t = au[ai], at[ai]
        start = at_time(day)
        nq = TQ_N[t]
        att = np.repeat(np.arange(n), nq)
        pos = np.arange(nq.sum()) - np.repeat(np.cumsum(nq) - nq, nq)
        flat = TQ_START[t][att] + pos
        qi, pts = TQ_Q[flat], TQ_PTS[flat]
        p = 1 / (1 + np.exp(-qa[qi] * (theta[u][att] - qb[qi])))
        ok = rng.random(len(qi)) < p
        secs = np.clip(rng.lognormal(np.log(40) + .25 * qb[qi], .5), 5, 300).astype(int)
        dur = np.bincount(att, secs, n).astype(int)
        score = np.round(100 * np.bincount(att, pts * ok, n) / np.bincount(att, pts, n), 1)
        done = start + dur
        status = np.where(rng.random(n) < .06, "abandoned", np.where(done > NOW, "in_progress", "completed"))
        comp = status == "completed"
        keep = comp[att]
        return dict(ai=ai, u=u, t=t, o=ao[ai], no=np.full(n, no), start=start, done=done, dur=dur, score=score,
                    passed=score >= t_pass[t], status=status, comp=comp, nq=nq, ncor=np.bincount(att, ok, n).astype(int),
                    proct=rng.random(n) < np.array(PROCTOR_P)[otype[ao[ai]]],
                    ratt=att[keep], rq=qi[keep], rok=ok[keep], rsec=secs[keep])

    first = np.flatnonzero((rng.random(A) < .92))
    sday = aday[first] + rng.integers(0, 8, len(first))
    r1 = simulate(first[sday <= ND - 1], sday[sday <= ND - 1], 1)
    retry = r1["comp"] & ~r1["passed"] & (rng.random(len(r1["ai"])) < np.array(RETAKE_P)[otype[r1["o"]]])  # ponytail: one retake max
    day2 = r1["done"][retry] // 86400 + rng.integers(1, 11, retry.sum())
    r2 = simulate(r1["ai"][retry][day2 <= ND - 1], day2[day2 <= ND - 1], 2)
    r2["ratt"] = r2["ratt"] + len(r1["ai"])
    R = {k: np.concatenate([r1[k], r2[k]]) for k in r1}
    n_att = len(R["ai"])
    comp, aid = R["comp"], np.arange(1, n_att + 1)
    has_done = np.zeros(A, dtype=bool)
    has_done[R["ai"][comp]] = True
    astatus = np.where(has_done, "completed", np.where(due < ND - 1, "expired", "pending"))
    W("test_assignments", ["id", "test_id", "organization_id", "user_id", "class_id", "assigned_date", "due_date", "status"],
      np.arange(1, A + 1), at + 1, ao + 1, au + 1, nul(class_of[au], class_of[au] == 0), dstr(aday), dstr(due), astatus)
    W("attempts", ["id", "assignment_id", "user_id", "test_id", "organization_id", "attempt_no", "status", "started_at",
                   "completed_at", "duration_sec", "score", "passed", "proctored"],
      aid, R["ai"] + 1, R["u"] + 1, R["t"] + 1, R["o"] + 1, R["no"], R["status"], tstr(R["start"]),
      nul(tstr(R["done"]), ~comp), nul(R["dur"], ~comp), nul(R["score"], ~comp), nul(R["passed"].astype(int), ~comp),
      R["proct"].astype(int))
    W("responses", ["id", "attempt_id", "question_id", "is_correct", "time_spent_sec"],
      np.arange(1, len(R["ratt"]) + 1), R["ratt"] + 1, R["rq"] + 1, R["rok"].astype(int), R["rsec"])

    # ---- warehouse: facts are one day old --------------------------------------------------------------------
    wh = comp & (R["done"] // 86400 <= LAST)
    ww = np.flatnonzero(wh)
    oname_t = np.array(TYPES)
    sub_name = np.array([s[0] for s in SUBJ])
    t_sub = np.array([t[1] for t in tests])
    done_key = np.zeros(n_att, dtype=np.int64)
    done_key[ww] = dkey(R["done"][ww] // 86400)
    W("fact_attempt", ["attempt_id", "date_key", "organization_id", "org_type", "org_region", "user_id", "test_id",
                       "test_subject", "attempt_no", "started_at", "completed_at", "duration_sec", "num_questions",
                       "num_correct", "score", "passed", "proctored"],
      aid[ww], done_key[ww], R["o"][ww] + 1, oname_t[otype[R["o"][ww]]], np.array(REGIONS)[region_i[R["o"][ww]]],
      R["u"][ww] + 1, R["t"][ww] + 1, sub_name[t_sub[R["t"][ww]]], R["no"][ww], tstr(R["start"][ww]), tstr(R["done"][ww]),
      R["dur"][ww], R["nq"][ww], R["ncor"][ww], R["score"][ww], R["passed"][ww].astype(int), R["proct"][ww].astype(int))
    rw = np.flatnonzero(wh[R["ratt"]])
    ra = R["ratt"][rw]
    W("fact_response", ["response_id", "attempt_id", "date_key", "organization_id", "org_type", "user_id", "test_id",
                        "question_id", "subject", "question_difficulty", "is_correct", "time_spent_sec"],
      rw + 1, ra + 1, done_key[ra], R["o"][ra] + 1, oname_t[otype[R["o"][ra]]], R["u"][ra] + 1, R["t"][ra] + 1,
      R["rq"][rw] + 1, sub_name[qsub[R["rq"][rw]]], np.round(qb[R["rq"][rw]], 3), R["rok"][rw].astype(int), R["rsec"][rw])

    sd = R["start"] // 86400  # daily_org_usage: grain org x attempt start date
    sel = np.flatnonzero(sd <= LAST)
    key = R["o"][sel] * 1000 + sd[sel]
    uk, inv = np.unique(key, return_inverse=True)
    cw = wh[sel]
    n_done = np.bincount(inv, cw, len(uk))
    mean_score = np.bincount(inv, np.where(cw, R["score"][sel], 0), len(uk)) / np.maximum(n_done, 1)
    active = np.bincount(np.searchsorted(uk, np.unique(key * 10_000_000 + R["u"][sel]) // 10_000_000), minlength=len(uk))
    W("daily_org_usage", ["date_key", "organization_id", "org_type", "attempts_started", "attempts_completed",
                          "active_users", "avg_score", "total_minutes"],
      dkey(uk % 1000), uk // 1000 + 1, oname_t[otype[uk // 1000]], np.bincount(inv), n_done.astype(int), active,
      nul(np.round(mean_score, 1), n_done == 0), (np.bincount(inv, np.where(cw, R["dur"][sel], 0), len(uk)) / 60).astype(int))

    pe = np.flatnonzero(wh & R["proct"])
    k = rng.poisson(.7, len(pe))
    ev_a = np.repeat(pe, k)
    ev_t = R["start"][ev_a] + (rng.random(len(ev_a)) * R["dur"][ev_a]).astype(int)
    ev_type = rng.choice(list(EVENTS), len(ev_a), p=[.4, .15, .25, .1, .1])
    W("proctoring_events", ["event_id", "attempt_id", "date_key", "organization_id", "user_id", "test_id", "event_time",
                            "event_type", "severity"],
      np.arange(1, len(ev_a) + 1), ev_a + 1, dkey(ev_t // 86400), R["o"][ev_a] + 1, R["u"][ev_a] + 1, R["t"][ev_a] + 1,
      tstr(ev_t), ev_type, [EVENTS[e] for e in ev_type])

    fa = np.full(A, -1)
    f1 = np.flatnonzero(R["no"] == 1)
    fa[R["ai"][f1]] = f1
    ci = np.flatnonzero((otype[ao] == 2) & (aday <= LAST))  # candidate_funnel: employer invites
    f = fa[ci]
    has = f >= 0
    started = has & (R["start"][f] // 86400 <= LAST)
    done = has & wh[f]
    sc = np.where(done, R["score"][f], 0)
    short = done & (rng.random(len(ci)) < 1 / (1 + np.exp(-(sc - 65) / 8)))
    inter = short & (rng.random(len(ci)) < .6)
    offer = inter & (rng.random(len(ci)) < .35)
    hire_day = R["done"][f] // 86400 + rng.integers(10, 41, len(ci))
    hire = offer & (rng.random(len(ci)) < .8) & (hire_day <= LAST)
    rank = started.astype(int) + done + short + inter + offer + hire
    W("candidate_funnel", ["id", "organization_id", "user_id", "test_id", "invited_at", "started_at", "completed_at",
                           "score", "stage", "hired_at"],
      np.arange(1, len(ci) + 1), ao[ci] + 1, au[ci] + 1, at[ci] + 1, dstr(aday[ci]), nul(tstr(R["start"][f]), ~started),
      nul(tstr(R["done"][f]), ~done), nul(sc, ~done), np.array(STAGES)[rank], nul(dstr(hire_day), ~hire))

    ds = [date(2024, 4, 1) + timedelta(i) for i in range((date(2027, 3, 31) - date(2024, 4, 1)).days + 1)]
    rows("dim_date", ["date_key", "date", "year", "quarter", "month", "month_name", "day_of_month", "day_of_week",
                      "day_name", "is_weekend", "fiscal_year", "fiscal_quarter"],
         [(d.year * 10000 + d.month * 100 + d.day, d.isoformat(), d.year, (d.month - 1) // 3 + 1, d.month,
           calendar.month_name[d.month], d.day, d.isoweekday(), calendar.day_name[d.weekday()], int(d.weekday() >= 5),
           d.year if d.month >= 4 else d.year - 1, ((d.month - 4) % 12) // 3 + 1) for d in ds])

    # ---- commerce (PostgreSQL): contracts bill on the 1st of the month, no proration ---------------------------
    rows("plans", ["id", "name", "segment", "price_per_seat"], PLANS)
    contracts, inv_rows = [], []
    cur_mrr, renewal = np.zeros(N), [None] * N
    for o in range(N):
        t = otype[o]
        plan = PLAN_BY_TYPE[t][int(rng.integers(len(PLAN_BY_TYPE[t])))]
        seats, s = max(10, round(ucount[o] * SEAT_FACTOR[t])), created[o]
        while s <= ND - 1:
            e, cancel = s + 364, None
            if churned[o] and s <= end_i[o] <= e:
                e = cancel = int(end_i[o])
            status = "cancelled" if cancel is not None else "expired" if e < ND - 1 else "active"
            mrr = round(PLANS[plan - 1][3] * seats, 2)
            contracts.append((len(contracts) + 1, o + 1, plan, str(dstr(s)), str(dstr(e)), 12, seats, mrr, status,
                              None if cancel is None else str(dstr(cancel))))
            inv_rows += [(o + 1, len(contracts), f, mrr) for f in _FIRSTS if s <= f <= e]
            cur_mrr[o] = 0 if cancel is not None else mrr
            renewal[o] = None if cancel is not None else str(dstr(e + 1))
            if cancel is not None:
                break
            s = e + 1
            seats = max(10, round(seats * rng.uniform(.9, 1.15)))
            if rng.random() < .2:
                plan = PLAN_BY_TYPE[t][int(rng.integers(len(PLAN_BY_TYPE[t])))]
    rows("contracts", ["id", "organization_id", "plan_id", "start_date", "end_date", "term_months", "seats", "mrr",
                       "status", "cancelled_at"], contracts)
    inv_rows.sort(key=lambda r: r[2])
    io, ic, idy, iam = (np.array(c) for c in zip(*inv_rows))
    I = len(io)
    r, past = rng.random(I), idy + 30 <= ND - 1
    istatus = np.where(past, np.where(r < .94, "paid", np.where(r < .98, "overdue", "void")), np.where(r < .4, "paid", "open"))
    W("invoices", ["id", "organization_id", "contract_id", "invoice_date", "due_date", "amount", "currency", "status"],
      np.arange(1, I + 1), io, ic, dstr(idy), dstr(idy + 30), iam, np.full(I, "USD"), istatus)
    paid = np.flatnonzero(istatus == "paid")
    pay_d = np.minimum(idy[paid] + rng.integers(0, 45, len(paid)), ND - 1)
    refund = np.flatnonzero(rng.random(len(paid)) < .02)
    ref_d = pay_d[refund] + rng.integers(5, 41, len(refund))
    refund = refund[ref_d <= ND - 1]
    ref_d = ref_d[ref_d <= ND - 1]
    P = len(paid) + len(refund)
    W("payments", ["id", "invoice_id", "organization_id", "paid_at", "amount", "method", "kind"],
      np.arange(1, P + 1), np.concatenate([paid, paid[refund]]) + 1, np.concatenate([io[paid], io[paid[refund]]]),
      dstr(np.concatenate([pay_d, ref_d])),
      np.concatenate([iam[paid], np.round(iam[paid[refund]] * rng.uniform(.3, 1, len(refund)), 2)]),
      rng.choice(["card", "bank_transfer", "po"], P, p=[.35, .45, .2]), ["payment"] * len(paid) + ["refund"] * len(refund))

    # ---- support tickets and CRM ------------------------------------------------------------------------------
    nt = rng.poisson(ucount / 12)
    to = np.repeat(np.arange(N), nt)
    tday = pick_days(rng, otype[to], start_i[to], end_i[to])
    o2 = np.argsort(tday, kind="stable")
    to, tday = to[o2], tday[o2]
    n_tk = len(to)
    tcreated = at_time(tday)
    res = tcreated + (rng.lognormal(np.log(18), 1.0, n_tk) * 3600).astype(int)
    is_open = res > NOW
    tuser = ofirst[to] + 1 + rng.integers(0, ucount[to])
    tstatus = np.where(is_open, np.where(rng.random(n_tk) < .5, "open", "pending"), np.where(rng.random(n_tk) < .7, "resolved", "closed"))
    csat = rng.choice([1, 2, 3, 4, 5], n_tk, p=[.05, .07, .13, .3, .45])
    W("support_tickets", ["id", "organization_id", "user_id", "created_at", "resolved_at", "category", "priority",
                          "channel", "status", "first_response_minutes", "csat"],
      np.arange(1, n_tk + 1), to + 1, nul(tuser, rng.random(n_tk) < .1), tstr(tcreated), nul(tstr(res), is_open),
      rng.choice(["billing", "technical", "content", "proctoring", "account"], n_tk, p=[.2, .35, .15, .15, .15]),
      rng.choice(["low", "normal", "high", "urgent"], n_tk, p=[.3, .5, .15, .05]),
      rng.choice(["email", "chat", "phone"], n_tk, p=[.5, .4, .1]), tstatus,
      rng.lognormal(np.log(45), .8, n_tk).astype(int) + 1, nul(csat, is_open | (rng.random(n_tk) > .55)))
    n_csm = max(3, round(15 * scale))
    csm = [fake.name() for _ in range(n_csm)]
    cid = rng.integers(1, n_csm + 1, N)
    risk = rng.random(N) < .1
    stage = np.where(churned, "churned", np.where(created > ND - 1 - 90, "onboarding", np.where(risk, "at_risk", "active")))
    lo_h = {"churned": (10, 35), "at_risk": (30, 55), "onboarding": (60, 80), "active": (65, 98)}
    health = np.array([rng.integers(*lo_h[s]) for s in stage])
    W("crm_accounts", ["id", "organization_id", "account_name", "segment", "region", "industry", "csm_id", "csm_name",
                       "lifecycle_stage", "health_score", "arr", "renewal_date", "last_contact_date"],
      np.arange(1, N + 1), np.arange(1, N + 1), oname, np.array(TYPES)[otype], np.array(REGIONS)[region_i],
      [rng.choice(INDUSTRIES) if t == 2 else "Education" for t in otype], cid, [csm[i - 1] for i in cid], stage, health,
      np.round(cur_mrr * 12, 2), renewal, dstr(end_i - np.where(churned, 0, rng.integers(0, 90, N))))
    return counts
