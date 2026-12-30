"""Check the integer and state-machine claims described in docs/invariants.md.

Run with z3-solver in an isolated development environment. The models are
explicitly scoped. These are not translations of the Rust or MLX binaries.
"""

from z3 import (
    And,
    BitVecs,
    Bools,
    If,
    Implies,
    Ints,
    LShR,
    Not,
    Or,
    Reals,
    Solver,
    get_version_string,
    sat,
    unsat,
)

RATE, CHUNK, MISSED, BREAK = 16000, 512, 10, 25
WINDOW, MAX_WAV = 12 * RATE, 2**32 - 1
checked, witnesses = [], []


def check(name, pre, claim, *, example=False):
    """Reject vacuous preconditions, timeouts and unexpected results."""
    s = Solver()
    s.set(timeout=12000, random_seed=19)
    s.add(pre)
    if s.check() != sat:
        raise RuntimeError(f"{name}: unreachable or unknown premises")
    s.add(Not(claim))
    result = s.check()
    if result != (sat if example else unsat):
        detail = s.model() if result == sat else s.reason_unknown()
        raise AssertionError(f"{name}: {result} {detail}")
    if example:
        witnesses.append(name)
        print("witness", name, str(s.model()).replace("\n", " "))
    else:
        checked.append(name)
        print("proved", name)


def inputs():
    draft, old = Bools("draft legacy")
    (review,) = Ints("review")
    # Missing, null, false, true. Null fails during deserialization.
    valid = And(review >= 0, review <= 3)
    accepted = Or(review == 3, And(review == 0, Not(draft), Not(old)))
    check(
        "drafts always require a positive review",
        And(valid, Or(draft, old), accepted),
        review == 3,
    )
    check(
        "negative or null review never enters training",
        And(valid, Or(review == 1, review == 2)),
        Not(accepted),
    )
    check(
        "manual rows may omit the flag",
        And(Not(draft), Not(old), review == 0),
        accepted,
    )
    check(
        "missing review was unsafe with the old default",
        And(old, review == 0, review != 2),
        review == 3,
        example=True,
    )
    # Abstract keys. An alias is stored only if it differs from the primary key.
    a, b, c, d = Ints("raw_a raw_b canonical_a canonical_b")
    overlap = Or(
        a == b, And(c != a, c == b), And(d != b, d == a), And(c != a, d != b, c == d)
    )
    check("equal canonical waveforms share a stored key", c == d, overlap)
    check(
        "raw identity alone can miss canonical equality",
        And(c == d, a != b),
        a == b,
        example=True,
    )


def audio():
    start, end, left, right, total = Ints("start end left right total")
    clip = And(
        0 <= left,
        left <= start,
        start <= end,
        end <= right,
        right <= total,
        total <= MAX_WAV,
        right - left >= RATE // 4,
        end - start <= 12 * RATE,
    )
    pad = RATE // 4
    x = If(start - pad > left, start - pad, left)
    a = If(x < right - pad, x, right - pad)
    y = If(end + pad > right, right, end + pad)
    b = If(y > a + pad, y, a + pad)
    check("padded span stays inside a valid split", clip, And(left <= a, b <= right))
    check("padding covers both words", clip, And(a <= start, b >= end))
    check("accepted duration", clip, And(pad <= b - a, b - a <= 15 * RATE))

    n, k, i, rem, rem2, width = Ints("n k i r r2 width")
    part = And(1 <= n, n <= MAX_WAV, k == (n + WINDOW - 1) / WINDOW)
    check(
        "balanced part count", part, And(1 <= k, (k - 1) * WINDOW < n, n <= k * WINDOW)
    )
    check(
        "partition multiplication fits usize",
        And(part, 0 <= i, i <= k),
        And(0 <= i * n, i * n <= 2**64 - 1),
    )
    # For successive Euclidean divisions by k the difference of quotients
    # satisfies width*k = n + r - r2. Adjacent endpoints use the same quotient.
    step = And(
        part, rem >= 0, rem < k, rem2 >= 0, rem2 < k, width * k == n + rem - rem2
    )
    check("part positive and at most 12s", step, And(width >= 1, width <= WINDOW))
    check(
        "a retry gap yields readable windows",
        And(step, n >= RATE // 4),
        width >= RATE // 4,
    )
    check("no short trailing fragment", step, And(width * k > n - k, width * k < n + k))
    t, chunk = Ints("t chunk")
    index = If(t <= CHUNK // 2, 0, (t - CHUNK // 2 + CHUNK - 1) / CHUNK)
    check(
        "first center at or past endpoint",
        And(t >= 0, chunk >= 0),
        (chunk >= index) == (chunk * CHUNK + CHUNK // 2 >= t),
    )
    lo, hi, count, s = Ints("lo hi count s")
    p = And(0 <= lo, lo < hi, hi <= count, s >= 0, s + MISSED <= count)
    intersects = And(s < hi, s + MISSED > lo)
    found = And(s >= lo - (MISSED - 1), s + MISSED <= hi + MISSED - 1)
    check("ten-frame run crosses exactly the selected windows", p, intersects == found)
    seam = And(p, count == 750, lo == 0, hi == 375, s == 374)
    check(
        "old per-window counter misses a split run",
        seam,
        Or(s + MISSED <= hi, s >= hi),
        example=True,
    )
    check(
        "adjacent VAD padding is disjoint",
        start >= end + BREAK,
        start * CHUNK - 2 * RATE // 5 >= end * CHUNK + 2 * RATE // 5,
    )
    check(
        "0.25s boundaries do not imply decodable speech",
        And(n == RATE // 4, count == n / CHUNK),
        count >= MISSED,
        example=True,
    )


def encoder():
    n, scale, i, j = Ints("samples scale i j")
    frames = (n + 80) / 160
    length = (frames - 7) / 2
    padded = (length + 3) / 4 * 4
    size = padded / scale
    p = And(n >= RATE // 4, n <= 15 * RATE, Or(scale == 1, scale == 2, scale == 4))
    check(
        "positive subsampled length",
        p,
        And(length > 0, padded >= length, padded - length < 4),
    )
    check("attention table fits without a fallback", p, And(size >= 1, size <= 750))
    indices = And(p, i >= 0, j >= 0, i < size, j < size)
    lag = size - 1 - i + j
    check(
        "attention gather stays inside the view",
        indices,
        And(lag >= 0, lag < 2 * size - 1),
    )
    check(
        "attention lag equals original coordinate",
        indices,
        lag + (750 - size) - 749 == j - i,
    )
    t, head = Ints("positions head")
    domain = And(1 <= t, t <= 750)
    width = 2 * t - 1
    stride = width - 1
    check(
        "rows cannot overlap and the four heads fit in i32",
        domain,
        And(Or(t == 1, stride >= t), t * width * 4 < 2**31),
    )
    base = head * t * width
    offset = base + (t - 1) + i * stride + j
    check(
        "strided attention reads the same row and lag within its own head",
        And(domain, 0 <= head, head < 4, 0 <= i, i < t, 0 <= j, j < t),
        And(
            offset == base + i * width + (t - 1 - i + j),
            offset >= base,
            offset < base + t * width,
        ),
    )
    check(
        "a valid attention view can have a zero row stride",
        domain,
        stride > 0,
        example=True,
    )
    check(
        "middle slice lies in the precomputed table",
        p,
        And(750 - size >= 0, 750 + size - 1 <= 1499),
    )
    k, l = Ints("extra1 extra2")
    check(
        "new token indices avoid stock pieces",
        And(0 <= k, k < 9),
        And(23 <= 23 + k, 23 + k < 32),
    )
    check(
        "two new syllables cannot share a row",
        And(k != l, k >= 0, l >= 0, k < 9, l < 9),
        23 + k != 23 + l,
    )
    used, capacity, size = Ints("used capacity bytes")
    admit = And(
        0 <= used,
        used <= capacity,
        capacity <= 512 * 2**20,
        size > 0,
        size <= capacity - used,
    )
    check(
        "cache cannot overrun its byte cap",
        admit,
        And(used + size <= capacity, capacity > 0),
    )
    check(
        "trainable encoder cannot admit entries",
        And(used == 0, capacity == 0, size > 0),
        Not(admit),
    )


def repeated_tokens():
    # Bounded real-arithmetic model: four occurrences, three distinct rows
    # available, one feature. The selector is shared across all features.
    ids = Ints("i0 i1 i2 i3")
    x = Reals("w0 w1 w2")
    dy = Reals("dy0 dy1 dy2 dy3")
    valid = And(*(And(i >= 0, i < 3) for i in ids))

    def select(i):
        return sum(If(i == j, v, 0) for j, v in enumerate(x))

    grads = [sum(If(i == j, g, 0) for i, g in zip(ids, dy)) for j in range(3)]
    check(
        "selector returns the original row",
        valid,
        And(*(select(i) == If(i == 0, x[0], If(i == 1, x[1], x[2])) for i in ids)),
    )
    check("transpose conserves total cotangent", valid, sum(grads) == sum(dy))
    check(
        "a repeated row receives all its cotangents",
        And(valid, ids[0] == 0, ids[1] == 0, ids[2] == 0, ids[3] != 0),
        grads[0] == sum(dy[:3]),
    )
    check(
        "an unused row receives no gradient",
        And(valid, *(i != 2 for i in ids)),
        grads[2] == 0,
    )


def lattice():
    frames, labels, t, u, d = Ints("frames labels t u d")
    cols = labels + 1
    p = And(
        frames > 0,
        labels >= 0,
        t >= 0,
        t < frames,
        u >= 0,
        u <= labels,
        d >= 0,
        d <= 4,
        t + d <= frames,
    )
    last = u == labels
    blank = And(d > 0, Or(t + d < frames, last))
    emission = And(Not(last), t + d < frames)
    i, end = t * cols + u, frames * cols
    b = If(t + d == frames, end, i + d * cols)
    e = i + d * cols + 1
    check("blank strictly advances", And(p, blank), And(i < b, b <= end))
    check(
        "sole terminal blank", And(p, blank), (b == end) == And(last, t + d == frames)
    )
    check(
        "emission strictly advances without reaching sink",
        And(p, emission),
        And(i < e, e < end),
    )
    check(
        "same-frame labels do not change time",
        And(p, emission, d == 0),
        e == t * cols + u + 1,
    )
    check(
        "nonterminal state admits a continuation",
        And(p, d == If(last, 1, 0)),
        Or(blank, emission),
    )
    check("the blank never has zero duration", And(p, blank), d > 0)
    check(
        "a zero-duration blank would make a self-loop",
        And(p, d == 0),
        i < i + d * cols,
        example=True,
    )
    # A blank and a label can both be legal at the same duration. Model
    # the chosen edge explicitly so the bound covers both continuations.
    (emit_label,) = Bools("emit_label")
    check(
        "lattice potential decreases",
        And(p, If(emit_label, emission, blank)),
        (frames - t - d) + (labels - u - If(emit_label, 1, 0))
        < (frames - t) + (labels - u),
    )


def resume():
    epoch, batches, r, j, epochs = Ints("epoch batches r j epochs")
    base = epoch * batches
    p = And(
        batches > 0,
        epoch >= 0,
        epoch < epochs,
        j >= 0,
        j < batches,
        epochs * batches <= 2**64 - 1,
        r >= 0,
        r <= epochs * batches,
    )
    offset = If(r > base, r - base, 0)
    check("skip exactly the completed prefix", p, (j >= offset) == (base + j >= r))
    check(
        "step fits the checked target",
        p,
        And(base + j >= 0, base + j + 1 <= epochs * batches),
    )
    check("complete resume has no updates", And(p, r == epochs * batches), j < offset)
    check(
        "an epoch boundary resumes at its first batch", And(p, r == base), offset == 0
    )
    check(
        "a partial epoch cannot restart at zero",
        And(p, r == base + 1, batches >= 2),
        offset == 0,
        example=True,
    )
    old, published, synced, removed = Bools("old published synced removed")
    # old denotes an existing valid generation. Before the first publication
    # there is no previous checkpoint to fall back to.
    order = And(Implies(published, synced), Implies(removed, published))
    check(
        "old or new generation valid on interruption",
        And(old, order),
        If(published, synced, Not(removed)),
    )
    check(
        "pruning first can leave no generation",
        And(old, removed, Not(published)),
        Not(removed),
        example=True,
    )


def packing():
    x, y = BitVecs("x y", 8)
    p = And(x >= -7, x <= 7, y >= -7, y <= 7)
    pair = (x + 8) | ((y + 8) << 4)
    check("INT4 low signed code round trip", p, (pair & 15) - 8 == x)
    check("INT4 high signed code round trip", p, LShR(pair, 4) - 8 == y)
    check("INT4 zero pair is offset", And(x == 0, y == 0), pair == 0x88)
    check(
        "rounding before clipping cannot fit +8 in INT4",
        And(x == 8, y == 0),
        (pair & 15) - 8 == x,
        example=True,
    )


if __name__ == "__main__":
    print("Z3", get_version_string())
    for group in (inputs, audio, encoder, repeated_tokens, lattice, resume, packing):
        group()
    print(f"{len(checked)} proved, {len(witnesses)} witnesses")
