import unittest,torch,copy
from contextlib import nullcontext
from .fast import group
from .singlepass import independent_backward
from cpt_jepa.gradient_cache import cached_profile_backward
from cpt_jepa.foundation_baselines import combined_objective
class Fast(unittest.TestCase):
    def test_group(self):
        for method in ['salun','retain_ft','cross','scar','bad_teacher','neggrad_plus','gradient_ascent','sure','scrub']:
            for v in ['full','locked','nommd']:
                for i in range(9):
                    t=('tinyimagenet',method,0,0,i,v)
                    self.assertEqual([j[4] for j in group(t)],list(range(3*(i//3),3*(i//3)+3)) if v=='full' and method!='scrub' else [i])
    def test_gradients(self):
        torch.manual_seed(811);torch.set_num_threads(1)
        x=torch.randn(17,9);y=torch.randint(5,(17,));teacher=torch.randn(17,5);bad=torch.randn(4,5)
        for method in ['retain_ft','salun','gradient_ascent','neggrad_plus','bad_teacher','scrub','recovery']:
            enc=torch.nn.Linear(9,12);head=torch.nn.Linear(12,5)
            def loss(z):
                logits=head(z)
                if method=='recovery':return torch.nn.functional.binary_cross_entropy_with_logits(logits[:,0],(y==0).float()),{}
                return combined_objective(method,logits,y,4,teacher,bad),{}
            def run(fn,**kw):
                head.zero_grad();enc.zero_grad()
                l,_=fn(lambda v,i:enc(v),x,loss,6,nullcontext,head.parameters(),True,**kw)
                return [l]+[p.grad.clone() for p in [*enc.parameters(),*head.parameters()]]
            for a,b in zip(run(cached_profile_backward),run(independent_backward,check=True)):torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
if __name__=='__main__':unittest.main()
