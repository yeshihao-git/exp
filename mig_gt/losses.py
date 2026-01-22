# coding=utf-8
import torch
import numpy as np
import torch.nn.functional as F

from typing import Optional, Tuple
import torch.nn as nn

def compute_info_bpr_loss(a_embeddings, b_embeddings, pos_edges, num_negs=300, reduction='mean', hard_negs=None):

    if isinstance(pos_edges, list):
        pos_edges = np.array(pos_edges)

    device = a_embeddings.device

    a_indices = pos_edges[:, 0]
    b_indices = pos_edges[:, 1]

    if isinstance(pos_edges, torch.Tensor):
        num_pos_edges = pos_edges.size(0)
    else:
        num_pos_edges = len(pos_edges)


    if hard_negs is None:
        num_b = b_embeddings.size(0)
        neg_b_indices = torch.randint(0, num_b, [num_pos_edges, num_negs]).to(device)
    else:
        a_hard_negs = hard_negs[b_indices]
        neg_b_columns = torch.randint(0, hard_negs.size(1), [num_pos_edges, num_negs]).to(device)
        # neg_b_columns are column indices (matrix)
        # retrieve the hard negatives via neg_b_columns from a_hard_negs
        neg_b_rows = torch.arange(num_pos_edges).unsqueeze(1).expand(-1, num_negs).to(device)
        neg_b_indices = a_hard_negs[neg_b_rows, neg_b_columns]



    embedded_a = a_embeddings[a_indices]
    embedded_b = b_embeddings[b_indices]
    embedded_neg_b = b_embeddings[neg_b_indices]
    

    embedded_combined_b = torch.cat([embedded_b.unsqueeze(1), embedded_neg_b], 1)

    logits = (embedded_combined_b @ embedded_a.unsqueeze(-1)).squeeze(-1)

    info_bpr_loss = F.cross_entropy(logits, torch.zeros([num_pos_edges], dtype=torch.int64).to(device), reduction=reduction)

    return info_bpr_loss


def compute_bpr_loss(a_embeddings, b_embeddings, pos_edges, reduction='mean'):
    """
    bpr is a special case of info_bpr, where num_negs=1
    """
    return compute_info_bpr_loss(a_embeddings, b_embeddings, pos_edges, num_negs=1, reduction=reduction)

    
def compute_l2_loss(params):
    """
    Compute l2 loss for a list of parameters/tensors
    """
    l2_loss = 0.0
    for param in params:
        l2_loss += param.pow(2).sum() * 0.5
    return l2_loss
    

def info_nce_loss(view1: torch.Tensor, view2: torch.Tensor, temperature: float) -> torch.Tensor:
    """Compute InfoNCE loss between two views.

    Args:
        view1: Tensor of shape [N, D]
        view2: Tensor of shape [N, D]
        temperature: Temperature scalar for softmax

    Returns:
        Mean InfoNCE loss (scalar tensor)
    """
    view1 = F.normalize(view1, dim=1)
    view2 = F.normalize(view2, dim=1)
    positive_score = torch.exp((view1 * view2).sum(dim=-1) / temperature)
    logits = torch.matmul(view1, view2.transpose(0, 1)) / temperature
    total_score = torch.exp(logits).sum(dim=1)
    cl_loss = -torch.log(positive_score / total_score)
    return cl_loss.mean()


def graph_contrastive_loss_from_concat(
    result_embed_view1: torch.Tensor,
    result_embed_view2: torch.Tensor,
    num_users: int,
    temperature: float,
    weight: float = 1.0,
) -> torch.Tensor:
    """Graph contrastive loss using two augmented views of concatenated user+item embeddings.

    This mirrors mentor.py where `result_embed_n1`/`result_embed_n2` are concatenations of
    [user_embeddings; item_embeddings]. The loss is InfoNCE for users plus InfoNCE for items.

    Args:
        result_embed_view1: Tensor of shape [num_users + num_items, D]
        result_embed_view2: Tensor of shape [num_users + num_items, D]
        num_users: Number of users at the head of the concatenation
        temperature: Temperature for InfoNCE
        weight: Scalar weight multiplier

    Returns:
        Weighted contrastive loss (scalar tensor)
    """
    users_v1 = result_embed_view1[:num_users]
    items_v1 = result_embed_view1[num_users:]
    users_v2 = result_embed_view2[:num_users]
    items_v2 = result_embed_view2[num_users:]

    loss_users = info_nce_loss(users_v1, users_v2, temperature)
    loss_items = info_nce_loss(items_v1, items_v2, temperature)
    return weight * (loss_users + loss_items)


def feature_mask_consistency_loss(
    user_rep: torch.Tensor,
    item_rep: torch.Tensor,
    projection: Optional[nn.Module] = None,
    dropout: float = 0.5,
    weight: float = 1.0,
    detach_targets: bool = True,
) -> torch.Tensor:
    """Feature masking consistency loss with optional projection module.

    Mirrors mentor.py behavior: apply dropout to current representations and compare with
    a (projected) target representation via cosine similarity. By default targets are
    detached (no gradients), matching the original implementation.

    Args:
        user_rep: User representation tensor [U, D]
        item_rep: Item representation tensor [I, D]
        projection: Optional nn.Module mapping D->D for target branch
        dropout: Dropout rate applied to current branch
        weight: Scalar loss weight
        detach_targets: If True, do not backprop through target branch (default True)

    Returns:
        Weighted consistency loss (scalar tensor)
    """
    user_cur = F.dropout(user_rep.clone(), dropout)
    item_cur = F.dropout(item_rep.clone(), dropout)

    user_tgt = user_rep.clone()
    item_tgt = item_rep.clone()
    if detach_targets:
        user_tgt = user_tgt.detach()
        item_tgt = item_tgt.detach()

    if projection is not None:
        if detach_targets:
            with torch.no_grad():
                user_tgt = projection(user_tgt)
                item_tgt = projection(item_tgt)
        else:
            user_tgt = projection(user_tgt)
            item_tgt = projection(item_tgt)

    loss_u = 1.0 - F.cosine_similarity(user_cur, user_tgt).mean()
    loss_i = 1.0 - F.cosine_similarity(item_cur, item_tgt).mean()
    return weight * (loss_u + loss_i)


def gaussian_stats(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (variance, mean) of a tensor.

    Args:
        x: Tensor of arbitrary shape

    Returns:
        (var, mean): two scalar tensors
    """
    return torch.var(x), torch.mean(x)


def align_loss_from_embeddings(
    result_embed: torch.Tensor,
    result_embed_guide: torch.Tensor,
    result_embed_v: torch.Tensor,
    result_embed_t: torch.Tensor,
    weight: float = 1.0,
) -> torch.Tensor:
    """Multi-modal distribution alignment loss across id, v, t, and fused (v+t) representations.

    The loss is the sum of L1 distances between means and variances for each pair among
    {id, v, t, v+t}, matching the implementation in mentor.py.

    Args:
        result_embed: Fused v+t representation [U+I, D]
        result_embed_guide: id representation duplicated/fused [U+I, D]
        result_embed_v: v-only fused representation [U+I, D]
        result_embed_t: t-only fused representation [U+I, D]
        weight: Scalar weight

    Returns:
        Weighted alignment loss (scalar tensor)
    """
    r_var, r_mean = gaussian_stats(result_embed)
    g_var, g_mean = gaussian_stats(result_embed_guide)
    v_var, v_mean = gaussian_stats(result_embed_v)
    t_var, t_mean = gaussian_stats(result_embed_t)

    loss = (
        torch.abs(g_var - r_var) + torch.abs(g_mean - r_mean)
        + torch.abs(g_var - v_var) + torch.abs(g_mean - v_mean)
        + torch.abs(g_var - t_var) + torch.abs(g_mean - t_mean)
        + torch.abs(r_var - v_var) + torch.abs(r_mean - v_mean)
        + torch.abs(r_var - t_var) + torch.abs(r_mean - t_mean)
        + torch.abs(v_var - t_var) + torch.abs(v_mean - t_mean)
    ).mean()
    return weight * loss