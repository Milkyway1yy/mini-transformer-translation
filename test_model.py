import unittest,torch
from model import Transformer
class MaskTests(unittest.TestCase):
    def test_no_future_leakage(self):
        torch.manual_seed(1);m=Transformer(12,12).eval();s=torch.tensor([[1,4,2,0]])
        a=torch.tensor([[1,5,6,7]]);b=torch.tensor([[1,5,9,8]])
        with torch.no_grad(): x=m(s,a);y=m(s,b)
        self.assertTrue(torch.allclose(x[:,:2],y[:,:2],atol=1e-6))
    def test_source_padding(self):
        m=Transformer(12,12).eval();t=torch.tensor([[1,6]])
        with torch.no_grad():a=m(torch.tensor([[1,4,2]]),t);b=m(torch.tensor([[1,4,2,0,0]]),t)
        self.assertTrue(torch.allclose(a,b,atol=1e-5))
if __name__=='__main__':unittest.main()
