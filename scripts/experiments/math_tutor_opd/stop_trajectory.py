"""Distil a teacher distribution over first-stop positions under the student's own policy."""
import torch
from torch.nn import functional as F


def trajectory_kl(student_logits, teacher_logits, valid, mode, initial_logits=None):
    """Length-normalized reverse KL on valid decisions plus the all-pass outcome."""
    teacher=teacher_logits.detach()
    p=student_logits.sigmoid()
    per_step=p*(F.logsigmoid(student_logits)-F.logsigmoid(teacher))
    per_step+=(1-p)*(F.logsigmoid(-student_logits)-F.logsigmoid(-teacher))
    if mode=="fixed":
        if initial_logits is None:
            raise ValueError("fixed visitation requires the starting policy")
        visitation=initial_logits.detach().sigmoid()
    elif mode=="detached":
        visitation=p.detach()
    elif mode=="online":
        visitation=p
    else:
        raise ValueError("unknown visitation mode")
    reach=torch.cat((torch.ones_like(visitation[:,:1]),visitation[:,:-1].cumprod(1)),1)
    loss=((reach*valid*per_step).sum(1)/valid.sum(1)).mean()
    return loss,reach
