import torch

from training.rl.gaussian_z_rl import group_advantages, surrogate


def test_surrogate_gradient_is_the_score_function():
    torch.manual_seed(0)
    N, T, D, sigma = 3, 5, 4, 0.5
    z = torch.randn(N, T, D, requires_grad=True)
    eps, adv = torch.randn(N, T, D), torch.randn(N)
    lens = torch.tensor([5.0, 3.0, 1.0])
    surrogate(z, eps, adv, lens, sigma).backward()
    valid = (torch.arange(T)[None] < lens[:, None])[..., None]
    expected = -adv[:, None, None] * eps / sigma / lens[:, None, None] / N * valid
    assert z.grad is not None
    torch.testing.assert_close(z.grad, expected)


def test_advantages_are_standardised_per_group():
    rewards = torch.tensor([0.0, 1.0, 10.0, 30.0, 5.0])
    lens = torch.tensor([1.0, 3.0, 2.0, 2.0, 4.0])
    groups = torch.tensor([0, 0, 1, 1, 2])
    adv = group_advantages(rewards, lens, groups)
    # Group 0, frame-weighted: mean 0.75, std sqrt(0.1875).
    torch.testing.assert_close(adv[:2], (rewards[:2] - 0.75) / 0.1875**0.5)
    torch.testing.assert_close(adv[2:4], torch.tensor([-1.0, 1.0]))
    assert adv[4] == 0  # a group of one has no baseline
    # Shifting one group's rewards leaves the other groups untouched.
    shifted = group_advantages(rewards + torch.tensor([0, 0, 100.0, 100.0, 0]), lens, groups)
    torch.testing.assert_close(shifted, adv)
