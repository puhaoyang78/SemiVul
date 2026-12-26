"""Small mathematical and end-to-end checks. All functions and models here are synthetic."""
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, RobertaConfig, RobertaForSequenceClassification

from scripts.run_formal_codebert import SHARED, candidate_steps, configuration, confidence_selection, full_epoch, optimize, train, validate
from src.data import CODEBERT
from src.io_utils import read_json
from src.model import initialize, schedule
from src.semisupervised import knn_graph, pnu_risk, propagate
from src.sampling import pnu_batches


def numerical(device):
    for u in (-4.,4.):
        margin = torch.tensor([1.]*8+[-1.]*8+[u]*16, requires_grad=True)
        loss, pn, nu, corr = pnu_risk(margin,.15)
        torch.testing.assert_close(pn,F.softplus(torch.tensor(-1.)))
        expected = .85*pn + (F.softplus(torch.tensor(-u))-.85*F.softplus(torch.tensor(1.))).relu()
        torch.testing.assert_close(nu,expected)
        torch.testing.assert_close(loss,(pn+expected)/2)
        assert (corr<0)==(u>0)
        loss.backward()
        assert (margin.grad[16:].abs().sum()==0)==(u>0)
    x = torch.rand((13,7),generator=torch.Generator().manual_seed(7))
    g = knn_graph(x,device,4,3,block=5)
    ref = F.normalize(x).numpy()
    scores = ref@ref.T
    np.fill_diagonal(scores,-np.inf)
    a = np.zeros((13,13))
    j = np.argsort(-scores,axis=1)[:,:4]
    i = np.arange(13)[:,None]
    a[i,j] = scores[i,j]**3
    w = a+a.T
    d = np.sqrt(w.sum(axis=0))
    w = w/d[:,None]/d[None,:]
    np.testing.assert_allclose(g.toarray(),w,atol=3e-7)
    visible = np.array([0,1,0,1]+[-1]*9)
    y, weight, info = propagate(g,visible,.99,20)
    source = np.zeros((13,2))
    source[np.arange(4),visible[:4]]=1
    z = np.linalg.solve(np.eye(13)-.99*g.toarray(),source)
    prob = z/z.sum(axis=1,keepdims=True)
    conf = 1+(prob*np.log2(prob)).sum(axis=1)
    conf /= conf.max()
    conf[:4]=1
    gold = prob.argmax(axis=1)
    gold[:4] = visible[:4]
    c = 1/np.bincount(gold)
    assert info['unreachable']==0
    np.testing.assert_array_equal(y,gold)
    np.testing.assert_allclose(weight,conf*c[gold]/c.mean(),atol=2e-5)
    print('PNU clipping and gradient, block KNN, normalized propagation, entropy and class weights passed')


def smoke(folder, device):
    model_dir = folder/'tiny'
    tokenizer = AutoTokenizer.from_pretrained(CODEBERT,local_files_only=True)
    RobertaForSequenceClassification(RobertaConfig(vocab_size=len(tokenizer),hidden_size=16,
            num_attention_heads=2,intermediate_size=32,num_hidden_layers=1)).save_pretrained(model_dir)
    ids, valid = list(range(1,68)), list(range(70,78))
    tokens = (tokenizer,{i:[0,10+i,5,2] for i in ids+valid})
    truth = [i%2 for i in valid]
    labels = {i:i%2 for i in ids[:18]}
    assert sorted(sum(full_epoch(ids,tokens[1],16,np.random.default_rng(9)),[]))==ids
    np.testing.assert_array_equal(confidence_selection(np.array([.5,.7,.2,.99,.99]),
                                  dict(confidence=.70,cap=4)),[3,4,2,1])
    teacher = None
    for arm in ('pnu','supervised','standard','lp','full'):
        out = folder/arm
        out.mkdir()
        train_labels = labels if arm!='full' else {i:i%2 for i in ids}
        setting = configuration('reveal',42,100 if arm=='full' else 10,arm,len(ids),train_labels)
        setting.update(model=str(model_dir),bf16=device.type=='cuda')
        usage, scores = train(setting,out,train_labels,ids,tokens,valid,truth,device)
        history = read_json(out/'validation.json')
        assert len(scores)==(5 if arm=='full' else 4)
        assert [r['step'] for r in history]==candidate_steps(setting,usage.get("rounds",()))
        assert usage['selected']==max(history,key=lambda r:r['pr_auc'])
        chosen = initialize(usage['selected']['checkpoint'],42,device)
        selected_p, _ = validate(chosen,tokens,valid,truth,setting,device)
        np.testing.assert_array_equal(selected_p,scores[history.index(usage['selected'])])
        if arm=='full':
            assert history[-1]['lr']==0 and all(r['lr']>0 for r in history[:-1])
        if arm in SHARED:
            if teacher is None:
                teacher = history[0]
            assert teacher==history[0] and history[0]['updates']==6
            assert all(r['labeled_draws']==54 and r['epochs']==3 for r in history)
            if arm=='lp':
                assert all(r['total_draws']==108 and r['updates']==9 for r in history[1:])
            if arm=='standard':
                assert all(r['pool_size']==49 for r in history[1:])
            loaded, replay = train(setting,out,train_labels,ids,tokens,valid,truth,device)
            assert loaded==usage
            np.testing.assert_array_equal(replay,scores)
        if arm=='lp':
            assert len(usage['rounds'])==3 and all(r['nodes']==len(ids) for r in usage['rounds'])
        if arm=='pnu':
            plain = initialize(model_dir,42,device)
            batches = np.concatenate(pnu_batches(labels,set(ids)-labels.keys(),42)[0])
            optimize(plain,tokens,batches,device,setting,schedule(plain,setting))
            last = initialize(history[-1]['checkpoint'],42,device)
            for k,v in plain.state_dict().items():
                torch.testing.assert_close(v,last.state_dict()[k],atol=0,rtol=0)
            plain.train()
            state = (torch.random.get_rng_state(),random.getstate(),np.random.get_state())
            validate(plain,tokens,valid,truth,setting,device)
            assert plain.training and torch.equal(state[0],torch.random.get_rng_state()) and state[1]==random.getstate()
            np.testing.assert_array_equal(state[2][1],np.random.get_state()[1])
    print('Synthetic PNU, shared teacher, supervised, SSL, LP, five epochs, stage reuse and identical final PNU weights with or without validation passed')


if __name__=='__main__':
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print('Device',device)
    numerical(device)
    with TemporaryDirectory() as tmp:
        smoke(Path(tmp),device)
