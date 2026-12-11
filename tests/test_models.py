import unittest
import torch
from nmt.models import Transformer, AttentiveGRU, generate


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_future_tokens_do_not_change_prefix(self):
        m = Transformer(20, 20, d=32, layers=1, dropout=0).eval()
        s = torch.tensor([[5, 6, 3, 0]])
        a = m(s, torch.tensor([[2, 7, 8, 9]]))
        b = m(s, torch.tensor([[2, 7, 10, 11]]))
        torch.testing.assert_close(a[:, :2], b[:, :2])

    def test_padding_invariance(self):
        for m in [
            Transformer(20, 20, d=32, layers=1, dropout=0),
            AttentiveGRU(20, 20, d=32, layers=1, dropout=0),
        ]:
            m.eval()
            t = torch.tensor([[2, 8]])
            torch.testing.assert_close(
                m(torch.tensor([[5, 6, 3]]), t),
                m(torch.tensor([[5, 6, 3, 0, 0]]), t),
                atol=1e-5,
                rtol=1e-5,
            )

    def test_position_ablation_has_identical_parameters(self):
        torch.manual_seed(42)
        a = Transformer(20, 20, d=32, position=True)
        torch.manual_seed(42)
        b = Transformer(20, 20, d=32, position=False)
        for x, y in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(x, y)

    def test_incremental_gru_matches_teacher_forcing(self):
        m = AttentiveGRU(20, 20, d=32, layers=1, dropout=0).eval()
        src = torch.tensor([[4, 5, 3], [6, 3, 0]])
        tgt = torch.tensor([[2, 9, 8], [2, 7, 6]])
        full = m(src, tgt)
        state = m.encode(src)
        steps = []
        for token in tgt.unbind(1):
            logits, state = m.step(token, state)
            steps.append(logits)
        torch.testing.assert_close(full, torch.stack(steps, 1))

    def test_small_batch_can_be_fit(self):
        m = Transformer(12, 12, d=32, layers=1, dropout=0)
        src = torch.tensor([[4, 5, 3], [6, 7, 3]])
        target = torch.tensor([[2, 8, 9, 3], [2, 10, 11, 3]])
        opt = torch.optim.Adam(m.parameters(), lr=0.01)
        for _ in range(100):
            loss = torch.nn.functional.cross_entropy(
                m(src, target[:, :-1]).reshape(-1, 12), target[:, 1:].reshape(-1)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.assertLess(loss.item(), 0.02)
        torch.testing.assert_close(generate(m, src, max_len=5), target[:, 1:])
