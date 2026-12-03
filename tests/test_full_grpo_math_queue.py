import importlib.util
import json
from pathlib import Path
import threading
import time
import pytest
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]


def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'rl'/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


math=load('full_grpo_math');queue=load('full_grpo_queue')


def test_chunked_probabilities_and_gradients_match_independent_dense_ce():
    torch.manual_seed(4)
    head=torch.nn.Linear(5,11,bias=False)
    model=math.TokenLogprobHead(head,chunk_size=2)
    hidden=torch.randn(1,7,5,requires_grad=True)
    labels=torch.tensor([[-100,-100,-100,3,2,8,1]])
    actual=model(hidden,labels,.8)
    expected=-F.cross_entropy(F.linear(hidden[0,2:6],head.weight).float()/.8,labels[0,3:],reduction='none')
    assert torch.allclose(actual,expected,atol=1e-6)
    actual_grad=torch.autograd.grad(actual.sum(),(hidden,head.weight),retain_graph=True)
    expected_grad=torch.autograd.grad(expected.sum(),(hidden,head.weight))
    assert all(torch.allclose(a,b,atol=1e-6) for a,b in zip(actual_grad,expected_grad))


def test_grpo_clipping_matches_manual_formula_and_frozen_reference():
    current=torch.tensor([-.2,-1.2],requires_grad=True)
    old=torch.tensor([-.4,-1.]);ref=old.clone()
    loss,stats=math.grpo_loss(current,old,ref,1.,beta=.01)
    ratio=(current-old).exp();delta=ref-current
    expected=(-torch.minimum(ratio,ratio.clamp(.8,1.2))+.01*(delta.exp()-delta-1)).mean()
    assert torch.allclose(loss,expected)
    loss.backward();assert current.grad is not None and bool(torch.isfinite(current.grad).all())
    assert not ref.requires_grad and torch.equal(ref,old)
    assert stats['sampled_tokens']==2


def test_probability_shape_and_large_staleness_fail_before_update():
    with pytest.raises(ValueError):math.grpo_loss(torch.zeros(2),torch.zeros(1),torch.zeros(2),1.)
    with pytest.raises(ValueError):math.grpo_loss(torch.tensor([-21.]),torch.tensor([0.]),torch.tensor([0.]),1.)


def responder(directory,wrong_identity=False):
    deadline=time.monotonic()+3
    path=directory/'requests/000001.json'
    while not path.exists() and time.monotonic()<deadline:time.sleep(.01)
    request=json.loads(path.read_text())
    queue.write(directory/'responses/000001.json',{'run_id':'other' if wrong_identity else request['run_id'],
        'request_sha256':request['request_sha256'],'status':'complete','result':{'ok':True}})


def test_queue_binds_reply_and_never_restarts_existing_history(tmp_path):
    client=queue.QueueClient(tmp_path,'run',timeout=3)
    worker=threading.Thread(target=responder,args=(tmp_path,));worker.start()
    assert client.call('start_weight_update')=={'ok':True};worker.join()
    with pytest.raises(ValueError):queue.QueueClient(tmp_path,'run')


def test_unknown_rpc_blocks_further_requests_and_preserves_original(tmp_path):
    client=queue.QueueClient(tmp_path,'run',timeout=.01)
    with pytest.raises(TimeoutError):client.call('start_weight_update')
    assert (tmp_path/'unknown/000001.json').exists()
    with pytest.raises(RuntimeError):client.call('start_weight_update')
    assert len(list((tmp_path/'requests').glob('*.json')))==1


def test_wrong_reply_identity_blocks_further_requests(tmp_path):
    client=queue.QueueClient(tmp_path,'run',timeout=3)
    worker=threading.Thread(target=responder,args=(tmp_path,True));worker.start()
    with pytest.raises(ValueError):client.call('start_weight_update')
    worker.join()
    with pytest.raises(RuntimeError):client.call('finish_weight_update')


def test_weight_updates_clear_both_language_and_visual_caches():
    worker=load('full_vllm_rollout_worker')
    class Engine:
        def __init__(self):self.calls=[]
        def reset_prefix_cache(self):self.calls.append('prefix')
        def reset_mm_cache(self):self.calls.append('multimodal')
    engine=Engine();worker.clear_updated_weight_caches(engine)
    assert engine.calls==['prefix','multimodal']


def test_meta_materialization_preserves_aliases_and_existing_cpu_values():
    with torch.device('meta'):
        model=torch.nn.Module()
        model.a=torch.nn.Linear(3,4,bias=False)
        model.b=torch.nn.Linear(3,4,bias=False)
        model.b.weight=model.a.weight
        model.register_buffer('freq',torch.empty(2))
    model.fixed=torch.nn.Parameter(torch.tensor([2.]),requires_grad=False)
    before=sum(p.numel() for p in model.parameters())
    math.materialize_meta_on_cpu(model)
    assert all(p.device.type=='cpu' and not p.is_meta for p in model.parameters())
    assert all(not b.is_meta for b in model.buffers())
    assert model.a.weight is model.b.weight
    assert sum(p.numel() for p in model.parameters())==before
    assert model.fixed.item()==2. and model.fixed.requires_grad is False
