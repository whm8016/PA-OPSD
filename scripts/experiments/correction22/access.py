"""Check the two handed-off GPUs, code, SSH/SCP round trip and frozen model."""
from . import hidden, UUID, PORT, R, PREV, sha, read, ACCESS, transport
if __name__=="__main__":
    hidden()
    p = PREV / ACCESS / "access.json"
    meta = read(p)
    assert sha(p)==read(p.with_name("verified.json"))["sha"] and meta["uuid"]==UUID and meta["port"]==PORT
    last = read(PREV/f"idle{PORT}_01/verified.json")
    assert not last["released"] and last["idle"] and last["uuid"]==UUID
    ping = read(R/f"connect01/{PORT}.json")
    assert ping["ref"]==sha(p) and ping["ok"]
    remote, _ = transport()
    remote.access(ACCESS)
    assert not read(R/ACCESS/"verified.json")["queue"]
