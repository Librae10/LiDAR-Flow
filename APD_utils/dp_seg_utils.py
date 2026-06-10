import torch
import math
 
 
def compute_error_matrix(x, weighted='None'):
    T = x.shape[0]
    error_matrix = torch.zeros((T, T), device=x.device)

    for s in range(T):
        for t in range(s + 1, T + 1):
            segment = x[s:t]
            start_vec = x[s]
            distance = float(t - s)

            if weighted in ('square', 'huber'):
                error_ = segment.sum(0) - distance * start_vec
                if weighted == 'square':
                    error = error_.pow(2).mean()
                else:  # 'huber'
                    coef = 0.00054
                    if len(start_vec.shape) == 3:
                        C, H, W = start_vec.shape
                        C = C * H * W
                    else:
                        C = start_vec.shape[0]
                    const = coef * math.sqrt(C)
                    error = (error_.pow(2) + const ** 2).sqrt().mean() - const
            else:
                error = torch.mean((segment.mean(dim=0) - start_vec) ** 2)

            error_matrix[s][t - 1] = error
    return error_matrix


def dp_segment_optimal(X, num_segments, weighted='None'):
    """
    General dynamic-programming segmentation function
    (supports single-sample / multi-sample + weighted / unweighted).

    Args:
        X: torch.Tensor of shape (T, D), or list of torch.Tensor, each of shape (T, D)
        num_segments: int, number of segments
        weighted: str, error weighting method. One of: 'None', 'square', 'huber'

    Returns:
        seg_list: list[int], segmentation cut points, including 0 and T
        total_error: float, total error
    """
    is_single = isinstance(X, torch.Tensor)
    X_list = [X] if is_single else X

    T = X_list[0].shape[0]
    if T < num_segments or num_segments < 1:
        raise ValueError("Sample length T must be >= num_segments and num_segments >= 1")

    error_matrix_sum = torch.zeros((T, T), device=X_list[0].device)
    for x in X_list:
        error_matrix_sum += compute_error_matrix(x, weighted=weighted)
    error_matrix_avg = error_matrix_sum / len(X_list)

    dp = torch.full((num_segments + 1, T + 1), float('inf'))
    backtrack = torch.full((num_segments + 1, T + 1), -1, dtype=torch.long)
    dp[0][0] = 0.0

    for k in range(1, num_segments + 1):
        for t in range(1, T + 1):
            for s in range(k - 1, t):
                cost = dp[k - 1][s] + error_matrix_avg[s][t - 1]
                if cost < dp[k][t]:
                    dp[k][t] = cost
                    backtrack[k][t] = s

    seg_list = [T]
    k, t = num_segments, T
    while k > 0:
        s = backtrack[k][t].item()
        seg_list.append(s)
        t = s
        k -= 1
    seg_list = sorted(seg_list)

    return seg_list, dp[num_segments][T].item()
