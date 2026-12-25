"""Restore list-shaped fields from complete responses, retain all original receipts."""

from .blind import R, read, dump, path, parse


def replay():
    for p in sorted(R.glob("runs/*/call*/response.json")):
        claim = read(p.with_name("claim.json"))
        i = claim["i"]
        h = claim["hash"]
        if path(i, h).exists():
            continue
        try:
            a = parse(read(p))
        except (AssertionError, ValueError, KeyError, TypeError):
            continue
        dump(
            path(i, h),
            dict(i=i, hash=h, attempt=p.parent.as_posix(), result=a, reparsed=True),
        )
        print(i)


if __name__ == "__main__":
    replay()
