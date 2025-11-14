import triton
import triton.language as tl
import torch
from .._utils import calculate_settings, MAX_FUSED_SIZE
from transformers.models.llama.modeling_llama import logger


@triton.jit
def _cross_entropy_forward(Logits, Logits_stride,
                           Loss,
                           Lse,
                           Labels,
                           N,
                           BLOCK_SIZE: tl.constexpr,):
    """
    """
    row = tl.program_id(0)
    Logits += row * Logits_stride
    Loss   += row
    Lse    += row
    Labels += row

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    # TODO: Fixup int32 locations to int64
    label_idx = tl.load(Labels).to(tl.int32)
    logits = tl.load(Logits + cols, mask = mask, other = -float("inf")).to(tl.float32)
    max_logits = tl.max(logits, 0)
    # Maximum stops overflow
    lse = tl.log(tl.sum(tl.exp(logits - max_logits), 0)) + max_logits
    tl.store(Lse, lse)

    if label_idx != -100:
        logits_label = tl.load(Logits + label_idx).to(tl.float32)
        loss = lse - logits_label
    else:
        loss = 0.0
    tl.store(Loss, loss)



@triton.jit
def _cross_entropy_backward(Logits, Logits_stride,
                            dLoss,   dLoss_stride,
                            Lse,
                            Lables,
                            N,
                            BLOCK_SIZE: tl.constexpr,):
    """
    """
    row= tl.program_id(0)
    Logits += row * Logits_stride
    dLoss  += row *  dLoss_stride
    cols = tl.arange(0, BLOCK_SIZE)


    mask = cols < N
    # TODO: Fixup int32 locations to int64
    label_idx = tl.load(Lables + row).to(tl.int32)

    if label_idx != -100:
        dloss = tl.load(dLoss)
    else:
        dloss = 0.0
    logits = tl.load(Logits + cols, mask = mask, other = 0).to(tl.float32)
    lse = tl.load(Lse + row)
    probs = tl.exp(logits - lse)

    probs = tl.where(cols == label_idx, probs - 1.0, probs)
    tl.store(Logits + cols, dloss * probs, mask = mask)



class Turbo_CrossEntropyLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels):
        M, N = logits.shape
        BLOCK_SIZE, num_warps = calculate_settings(N)
        losses    = torch.empty(M, dtype = torch.float32, device = "cuda")
        logsumexp = torch.empty(M, dtype = torch.float32, device = "cuda")

        _cross_entropy_forward[(M,)](
            logits, logits.stride(0),
            losses,
            logsumexp,
            labels,
            N,
            BLOCK_SIZE = BLOCK_SIZE,
            num_warps  = num_warps,
        )

        ctx.BLOCK_SIZE = BLOCK_SIZE
        ctx.num_warps = num_warps
        ctx.save_for_backward(logits, logsumexp, labels)
        return losses
    

    @staticmethod
    def backward(ctx, dlosses):
        logits, logsumexp, labels = ctx.saved_tensors
        M, N = logits.shape

        _cross_entropy_backward[(M,)](
            logits,   logits.stride(0),
            dlosses, dlosses.stride(0),
            logsumexp,
            labels,
            N,
            BLOCK_SIZE = ctx.BLOCK_SIZE,
            num_warps  = ctx.num_warps,
        )
        return logits, None, None,
    



slow_cross_entropy_loss = torch.nn.functional.cross_entropy

def Turbo_cross_entropy_loss(logits, labels):
    """
    Arguments:
        logits: (batch, seq_len, vocab_size)
        labels: (batch, seq_len,)
    Returns:
        losses: float
    """
    batch, seq_len, d = logits.shape
    assert(labels.shape == (batch, seq_len))

    if d > MAX_FUSED_SIZE:
        logger.warning_once(
            f"Turbo: Vocab size of {d} exceeds the max CUDA blocksize of {MAX_FUSED_SIZE}.\n"\
            "We will use Pytorch's CrossEntropyLoss\n"\
        )
        loss = slow_cross_entropy_loss(
            logits.float().view(batch*seq_len, d), # Must cast to float32 for numerical stability
            labels.view(-1),
        )
        return loss
    else:
        loss = Turbo_CrossEntropyLoss.apply(
            logits.view(batch*seq_len, d),
            labels.view(-1),
        )
        n_items = torch.count_nonzero(labels != -100)
        return loss.sum() / n_items
    

