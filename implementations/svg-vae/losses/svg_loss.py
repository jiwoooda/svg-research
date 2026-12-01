import torch
import torch.nn.functional as F

CMD_EOS = 3  # data/svg_tokenizer.py의 EOS 커맨드 인덱스와 같아야 한다
LOG_SIGMA_MIN, LOG_SIGMA_MAX = -7.0, 7.0


def sequence_masks(target_cmd: torch.Tensor, eos_index: int = CMD_EOS) -> tuple[torch.Tensor, torch.Tensor]:
    """패딩을 손실에서 제외하기 위한 마스크.

    토크나이저는 시퀀스 뒤를 EOS로 채운다. 그대로 두면 패딩 위치의 "EOS 예측"과
    (0, 0) 좌표가 손실 대부분을 차지해 학습이 패딩을 맞추는 쪽으로 끌려간다.

    Returns:
        cmd_mask: 커맨드 손실 대상 — 첫 EOS까지(포함). 종료 시점은 학습해야 한다.
        arg_mask: 좌표 손실 대상 — EOS가 아닌 실제 커맨드 위치만.
    """
    is_eos = target_cmd == eos_index
    eos_seen = is_eos.long().cumsum(dim=-1)
    cmd_mask = (eos_seen == 0) | ((eos_seen == 1) & is_eos)
    arg_mask = eos_seen == 0
    return cmd_mask, arg_mask


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(values.dtype)
    return (values * mask).sum() / mask.sum().clamp(min=1.0)


def command_loss(
    cmd_logits: torch.Tensor,
    target_cmd: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Compute cross-entropy loss for SVG command prediction.

    Args:
        cmd_logits: Predicted command logits (batch, seq_len, 4)
        target_cmd: Target command indices (batch, seq_len)
        mask: Positions to include (batch, seq_len). None이면 첫 EOS까지.

    Returns:
        Command classification loss
    """
    if mask is None:
        mask, _ = sequence_masks(target_cmd)
    ce = F.cross_entropy(
        cmd_logits.reshape(-1, cmd_logits.size(-1)), target_cmd.reshape(-1), reduction="none"
    )
    return _masked_mean(ce, mask.reshape(-1))


def mdn_loss(
    pi_logits: torch.Tensor,
    mu: torch.Tensor,
    log_sigma: torch.Tensor,
    target_args: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Compute Mixture Density Network negative log-likelihood loss.

    Args:
        pi_logits: Mixture weight logits (batch, seq_len, num_mixture)
        mu: Coordinate means (batch * seq_len, num_mixture, 2)
        log_sigma: Coordinate log stds (batch * seq_len, num_mixture, 2)
        target_args: Target coordinates (batch, seq_len, 2)
        mask: Positions to include (batch, seq_len). None이면 전체.

    Returns:
        MDN negative log-likelihood loss
    """
    # log(softmax + eps) 대신 log_softmax — 작은 혼합 가중치에서도 수치적으로 안정적
    log_pi = F.log_softmax(pi_logits.reshape(-1, pi_logits.size(-1)), dim=-1)

    # sigma가 0/무한대로 발산해 NaN이 나는 것을 막는다
    sigma = torch.exp(log_sigma.clamp(LOG_SIGMA_MIN, LOG_SIGMA_MAX))
    target_flat = target_args.reshape(-1, 1, 2)  # (batch * seq_len, 1, 2)

    normal = torch.distributions.Normal(mu, sigma)
    log_prob = normal.log_prob(target_flat).sum(-1)  # Sum over 2D coordinates

    nll = -torch.logsumexp(log_prob + log_pi, dim=-1)  # (batch * seq_len,)
    if mask is None:
        return nll.mean()
    return _masked_mean(nll, mask.reshape(-1))


def svg_decoder_loss(
    cmd_logits: torch.Tensor,
    pi_logits: torch.Tensor,
    mu: torch.Tensor,
    log_sigma: torch.Tensor,
    target_cmd: torch.Tensor,
    target_args: torch.Tensor,
    cmd_weight: float = 1.0,
    mdn_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute full SVG decoder loss: command CE + MDN NLL (패딩 제외).

    Args:
        cmd_logits: Predicted command logits
        pi_logits: Mixture weight logits
        mu: Coordinate means
        log_sigma: Coordinate log stds
        target_cmd: Target command indices
        target_args: Target coordinates
        cmd_weight: Weight for command loss
        mdn_weight: Weight for MDN loss

    Returns:
        total_loss: Combined loss
        cmd_loss: Command loss component
        mdn_loss_val: MDN loss component
    """
    cmd_mask, arg_mask = sequence_masks(target_cmd)
    cmd_loss_val = command_loss(cmd_logits, target_cmd, cmd_mask)
    mdn_loss_val = mdn_loss(pi_logits, mu, log_sigma, target_args, arg_mask)

    total_loss = cmd_weight * cmd_loss_val + mdn_weight * mdn_loss_val

    return total_loss, cmd_loss_val, mdn_loss_val
