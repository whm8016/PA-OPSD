"""Use a completed, historically checkable first sentence; never parse a future token."""
import re
def eligible(text,good,bad):
    if text.count('。')!=1 or not text.endswith('。') or len(text)>42:return False
    ids=re.findall(r'\[(\d+)\]',text)
    if len(ids)!=1:return False
    return any(ids[0] in valid and text.endswith(flag+'了。') for flag,valid in [('做对',good),('做错',bad)])
