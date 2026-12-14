"""A fixed trajectory teacher mixed with an observed first-stop outcome."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def verified_teacher_logits(teacher_logits, labels, valid):
    """Conditional continuation logits of 0.5 * original + 0.5 * gold outcome mass.

    Valid positions end at the first error, or at the last step of a correct answer.
    Consequently the gold trajectory reaches every valid position.
    """
    if teacher_logits.shape!=labels.shape or labels.shape!=valid.shape or valid.dtype!=torch.bool:
        raise ValueError("teacher, binary labels and validity mask must align")
    if (valid.sum(1)==0).any() or (valid[:,1:] & ~valid[:,:-1]).any():
        raise ValueError("expected nonempty left-aligned prefixes")
    if (((labels!=0)&(labels!=1)&valid).any() or (((labels[:,:-1]==0)&valid[:,1:]).any())):
        raise ValueError("valid labels must be continues followed by at most one final stop")
    log_continue=F.logsigmoid(teacher_logits)
    log_stop=F.logsigmoid(-teacher_logits)
    reach=torch.cat((torch.zeros_like(log_continue[:,:1]),log_continue[:,:-1].cumsum(1)),dim=1)
    log_one=torch.zeros_like(teacher_logits)
    log_zero=torch.full_like(teacher_logits,-torch.inf)
    # The identical 0.5 factors cancel in the odds.
    numerator=torch.logaddexp(reach+log_continue,torch.where(labels==1,log_one,log_zero))
    denominator=torch.logaddexp(reach+log_stop,torch.where(labels==0,log_one,log_zero))
    return (numerator-denominator).masked_fill(~valid,0)


def teacher_forward_kl(student,teacher,valid):
    """Full forward trajectory KL using the fixed teacher's reach probability."""
    teacher=teacher.detach()
    p=teacher.sigmoid()
    reach=torch.cat((torch.ones_like(p[:,:1]),p[:,:-1].cumprod(1)),dim=1)
    per=p*(F.logsigmoid(teacher)-F.logsigmoid(student))+(1-p)*(F.logsigmoid(-teacher)-F.logsigmoid(-student))
    return ((valid*reach*per).sum(1)/valid.sum(1)).mean()
