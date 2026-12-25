"""Validate frozen data partitions and candidate protocols."""
import argparse
import json
from pathlib import Path
import numpy as np
from .data import read_manifest, load_features
from .retrieval import pack, StrictRelationIndex


def audit(root, native_dir):
    root=Path(root)
    metadata=json.loads((root/'metadata.json').read_text())
    sizes=list(metadata['sizes'].values())
    features=load_features(root/'features',sizes)
    known=np.load(root/'all_known_positive_keys.npy')
    reports={}
    for folder in sorted((root/'protocols').iterdir()):
        if not folder.is_dir():continue
        m=read_manifest(folder);facts=np.load(folder/'train_facts.npy');factkeys=pack(facts,sizes)
        assert len(np.unique(factkeys))==len(facts)
        positive={};report={'counts':{},'negative_known_positive_overlap':0}
        for split in ['train','valid','test','independent']:
            fname=split+'_candidates.npz' if m['mode']=='ranking' and split!='train' else split+'.npz'
            with np.load(folder/fname,allow_pickle=False) as z:
                if 'positive' in z.files:
                    positive[split]=z['positive'];arrays=[z['positive'],z['negative']]
                    neg=z['negative'];report['counts'][split]={'positive':len(z['positive']),'negative':len(neg)}
                else:
                    positive[split]=z['drug'][:,0];arrays=[z[k] for k in ['drug','microbe','disease','random']]
                    assert all(np.array_equal(x[:,0],positive[split]) for x in arrays)
                    assert all(x.shape[1:]==(30,3) for x in arrays)
                    for axis,x in enumerate(arrays):
                        keys=pack(x,sizes)
                        assert np.all(np.diff(np.sort(keys,axis=1),axis=1)!=0)
                        if axis<3:
                            for other in range(3):
                                if other!=axis:assert (x[:,:,other]==x[:,:1,other]).all()
                    neg=np.concatenate([x[:,1:].reshape(-1,3) for x in arrays]);report['counts'][split]={'positive':len(positive[split]),'candidates_per_group':30,'scenarios':4}
                assert all(x.dtype.kind in 'iu' and np.all(x>=0) and np.all(x<np.array(sizes)) for x in arrays)
                n=int(np.isin(pack(neg,sizes),known).sum());assert n==0,(folder.name,split,n)
                report['negative_known_positive_overlap']+=n
        # Every support fact is supervised training-positive material, never validation/test positive.
        assert np.isin(factkeys,pack(positive['train'],sizes)).all()
        for a,b in [('train','valid'),('train','test'),('train','independent'),('valid','test'),('valid','independent'),('test','independent')]:
            assert np.intersect1d(pack(positive[a],sizes),pack(positive[b],sizes)).size==0,(folder.name,a,b)
        if folder.name.startswith('cold_'):
            axis=['drug','microbe','disease'].index(folder.name[5:]);train_entities=np.unique(positive['train'][:,axis])
            for split in ['valid','test']:
                assert np.intersect1d(train_entities,positive[split][:,axis]).size==0,(folder.name,split)
            report['cold_entity_training_overlap']=0
        with_index=StrictRelationIndex(facts,sizes,20261213,Path(native_dir)/folder.name)
        q=np.concatenate([positive[k][:3] for k in ['train','valid','test']]);r=with_index.retrieve(q,64,1)
        f=facts[np.maximum(r,0)];bad=((f[:,:,:2]==q[:,None,:2]).all(-1)|(f[:,:,1:]==q[:,None,1:]).all(-1))&(r>=0)
        assert not bad.any();report['retrieval_strict_mask_violations']=int(bad.sum());with_index.close()
        reports[folder.name]=report
    return {'passed':True,'sizes':metadata['sizes'],'feature_dimensions':features.dimensions,'protocols':reports}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',default='data');p.add_argument('--output',default='runs/data_audit.json');a=p.parse_args()
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
    result=audit(a.data,output.parent/'audit_native');output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
