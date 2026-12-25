"""Check the reserved instance for other jobs in this user's OPSD runs. No commands or arguments logged."""
import sys,datetime,re
from . import R,DEVICES,hidden,dump
from ..dk_teacher128.remote import connect

def check(tag):
    hidden()
    assert re.fullmatch('busy[0-9]{2}',tag)
    path=R/tag
    path.mkdir()
    ctl=connect(R,21592,DEVICES[21592])
    s=ctl.ship
    result=s.ssh(s.identity()+'''
nvidia-smi --query-gpu=uuid,name,utilization.gpu,memory.used --format=csv,noheader
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
  case "$p" in (*[!0-9]*|'') continue;; esac
  if [ -O "/proc/$p" ]; then
    loc=$(readlink "/proc/$p/cwd" || true)
    case "$loc" in
      "$HOME"/opsd-bupt/runs/*) printf "OPSD %s " "$p"; printf '%s' "$loc" | cut -d/ -f5- | cut -c1-135; printf '\\n';;
      *) echo "other activity";;
    esac
  fi
done
''').strip()
    assert result.startswith(DEVICES[21592])
    record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),gpu=result,port=21592)
    dump(path/'summary.json',record)
    print(result)

if __name__=='__main__':check(sys.argv[1])
